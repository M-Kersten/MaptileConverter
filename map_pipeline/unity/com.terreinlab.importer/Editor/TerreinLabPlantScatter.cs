using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

namespace TerreinLab.Importing
{
    /// <summary>
    /// Scatters Megascans plants over the lawns, verges and unpaved ground of a TerreinLab model,
    /// as <c>landcover.png</c> marks them, into a <see cref="TerreinLabPlantData"/> drawn by a
    /// <see cref="TerreinLabPlantField"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Where.</b> <c>landcover.png</c> beside the FBX holds one surface class per pixel, row 0 at
    /// the north edge, covering <c>bbox_rd</c> exactly (<c>write_land_cover</c> in
    /// <c>src/surfaces.py</c>). It is read straight from disk with
    /// <see cref="ImageConversion.LoadImage(Texture2D, byte[], bool)"/>, so the importer's settings for it --
    /// compressed, resized, unreadable -- cannot change the classes. Class 2 (<c>CLASS_GREEN</c>:
    /// lawns, verges, planted beds) gets a grass mix, class 4 (<c>CLASS_UNPAVED</c>: bare and
    /// half-paved ground) a sparse cover of weeds.
    /// </para>
    /// <para>
    /// <b>How.</b> A jittered grid per class, one point per cell, the cell size set by the
    /// density. The grid is laid out in RD from RD zero, not from the area or the camera, and each
    /// cell's point, plant, turn and size come from a hash of the cell
    /// (<see cref="TerreinLabHash"/>), so scattering again over a different radius, or after the
    /// area was rebuilt, puts the same tuft in the same spot. Each point is dropped onto the
    /// ground with a ray (<see cref="TerreinLabGround"/>), so the grass follows the terrain and
    /// skips nothing the ground objects do not cover. Plants stand upright and turn about the
    /// vertical only: grass grows toward the sky, not along the slope.
    /// </para>
    /// <para>
    /// <b>What is kept.</b> The plants go into an asset next to the scene, not into the scene:
    /// the scene stays small and quick to save, and the asset is written whole each time. Undo
    /// takes the field in the scene back, not the asset's contents.
    /// </para>
    /// </remarks>
    internal static class TerreinLabPlantScatter
    {
        /// <summary>The child of the model root that carries the <see cref="TerreinLabPlantField"/>.</summary>
        public const string FieldObjectName = "Plants_Megascans";

        /// <summary>The land cover class of lawns, verges and planted beds (<c>CLASS_GREEN</c> in <c>src/surfaces.py</c>).</summary>
        public const int ClassGreen = 2;

        /// <summary>The land cover class of unpaved ground (<c>CLASS_UNPAVED</c> in <c>src/surfaces.py</c>).</summary>
        public const int ClassUnpaved = 4;

        /// <summary>
        /// The side of a chunk in metres: small enough to cull well along a street, large enough
        /// that a 300 m view is a few hundred chunks, not thousands.
        /// </summary>
        public const float ChunkSizeM = 32f;

        /// <summary>Where the data goes when the scene has not been saved yet.</summary>
        public const string FallbackFolder = "Assets/TerreinLab";

        static readonly ulong Salt = TerreinLabHash.Salt("TerreinLab.plants");

        /// <summary>What the Scatter plants window asks for.</summary>
        public sealed class Settings
        {
            /// <summary>The plants to scatter, with their weights per class.</summary>
            public List<TerreinLabPlantPrototype> Prototypes = new List<TerreinLabPlantPrototype>();

            /// <summary>Plants a square metre on lawns and verges.</summary>
            public float GreenPerSquareMetre = 2f;

            /// <summary>Plants a square metre on unpaved ground.</summary>
            public float UnpavedPerSquareMetre = 0.3f;

            /// <summary>Only within this many metres of the Scene view pivot; 0 for the whole area.</summary>
            public float RadiusM = 150f;

            /// <summary>The most plants in all; the density is thinned evenly to stay under it.</summary>
            public int InstanceCap = 300000;

            /// <summary>Any number; another seed gives another, equally fixed, scatter.</summary>
            public int Seed = 1;

            /// <summary>The smallest uniform scale of a plant.</summary>
            public float MinScale = 0.8f;

            /// <summary>The largest uniform scale of a plant.</summary>
            public float MaxScale = 1.2f;

            /// <summary>The most Megascans variants to take of each plant.</summary>
            public int MaxVariants = 6;
        }

        /// <summary>One plant's share of a class: a range of variants and its weight.</summary>
        struct Share
        {
            public int FirstVariant;
            public int VariantCount;
            public float Weight;
        }

        struct Plant
        {
            public int Variant;
            public Vector3 Position;
            public float Yaw;
            public float Scale;
            public int ChunkX;
            public int ChunkZ;
            public int Order;
        }

        /// <summary>The land cover map: one class per pixel over the model's RD area.</summary>
        sealed class LandCover
        {
            public int Width;
            public int Height;
            // Rows from the south edge up, as Texture2D holds them after LoadImage.
            public byte[] Classes;
            public double XMin;
            public double YMin;
            public double XMax;
            public double YMax;

            public double PixelWidth => (XMax - XMin) / Width;

            public double PixelHeight => (YMax - YMin) / Height;

            public int ClassAt(double x, double y)
            {
                int column = (int)Math.Floor((x - XMin) / PixelWidth);
                int row = (int)Math.Floor((y - YMin) / PixelHeight);
                if (column < 0 || row < 0 || column >= Width || row >= Height)
                    return -1;
                return Classes[row * Width + column];
            }
        }

        /// <summary>
        /// Scatters the plants for a model, replacing any scattered before.
        /// </summary>
        /// <param name="model">The model.</param>
        /// <param name="settings">What the window asked for.</param>
        /// <param name="message">What was done, or why nothing was.</param>
        /// <returns>True when the plants were scattered.</returns>
        public static bool Scatter(TerreinLabModel model, Settings settings, out string message)
        {
            if (model == null)
            {
                message = "select a TerreinLab model, or anything in one, in the Hierarchy.";
                return false;
            }
            if (double.IsNaN(model.BboxRdXMin) || double.IsNaN(model.BboxRdXMax)
                || double.IsNaN(model.BboxRdYMin) || double.IsNaN(model.BboxRdYMax))
            {
                message = model.name + " does not know its area (bbox_rd). Run Tools/TerreinLab/Reimport models.";
                return false;
            }
            if (!TerreinLabModelSelection.TryFindFile(model, TerreinLabNames.LandCoverFile, out string landCoverPath, out string problem)
                || !TryLoadLandCover(landCoverPath, model, out LandCover map, out problem))
            {
                message = problem;
                return false;
            }

            // The area: the model's, or the part of it within the radius of the Scene view pivot.
            double x0 = map.XMin, y0 = map.YMin, x1 = map.XMax, y1 = map.YMax;
            bool limited = settings.RadiusM > 0f;
            double radius = settings.RadiusM;
            RdNapPosition centre = default;
            if (limited)
            {
                if (!TerreinLabModelSelection.TryGetSceneViewPivot(model, out centre))
                {
                    message = "open a Scene view to scatter around its pivot, or set the radius to 0 for the whole area.";
                    return false;
                }
                x0 = Math.Max(x0, centre.RdX - radius);
                y0 = Math.Max(y0, centre.RdY - radius);
                x1 = Math.Min(x1, centre.RdX + radius);
                y1 = Math.Min(y1, centre.RdY + radius);
                if (x0 >= x1 || y0 >= y1)
                {
                    message = "the Scene view pivot is not over " + model.name + "; frame the area first (F on the model).";
                    return false;
                }
            }

            // The plants: every variant of every enabled prototype, and each prototype's share
            // of each class.
            var variants = new List<TerreinLabPlantData.Variant>();
            var variantBounds = new List<Bounds>();
            var greenShares = new List<Share>();
            var unpavedShares = new List<Share>();
            var materials = new List<Material>();
            var skipped = new List<string>();
            foreach (TerreinLabPlantPrototype prototype in settings.Prototypes)
            {
                if (prototype == null || !prototype.enabled
                    || (prototype.greenWeight <= 0f && prototype.unpavedWeight <= 0f))
                    continue;
                List<TerreinLabPlantData.Variant> loaded =
                    prototype.LoadVariants(settings.MaxVariants, materials, out string why);
                if (loaded.Count == 0)
                {
                    skipped.Add(prototype.DisplayName + " (" + why + ")");
                    continue;
                }
                int first = variants.Count;
                foreach (TerreinLabPlantData.Variant variant in loaded)
                {
                    variants.Add(variant);
                    variantBounds.Add(TerreinLabModelSelection.TransformBounds(
                        variant.MeshMatrix, variant.GetMesh(0).bounds));
                }
                if (prototype.greenWeight > 0f)
                    greenShares.Add(new Share { FirstVariant = first, VariantCount = loaded.Count, Weight = prototype.greenWeight });
                if (prototype.unpavedWeight > 0f)
                    unpavedShares.Add(new Share { FirstVariant = first, VariantCount = loaded.Count, Weight = prototype.unpavedWeight });
            }
            if (variants.Count == 0)
            {
                message = "no plants to scatter. Use Find Megascans plants in the window, or add a plant's folder"
                    + (skipped.Count > 0 ? "; these did not load: " + string.Join(", ", skipped) : "") + ".";
                return false;
            }

            var classes = new[]
            {
                (Code: ClassGreen, Density: (double)settings.GreenPerSquareMetre, Shares: greenShares),
                (Code: ClassUnpaved, Density: (double)settings.UnpavedPerSquareMetre, Shares: unpavedShares),
            };

            // Thinned evenly rather than cut off where the cap is reached, so a whole-area
            // scatter is sparse everywhere instead of dense in the south and missing in the north.
            double expected = 0.0;
            long[] pixels = CountPixels(map, x0, y0, x1, y1, limited, centre, radius, ClassGreen, ClassUnpaved);
            double pixelArea = map.PixelWidth * map.PixelHeight;
            for (int c = 0; c < classes.Length; c++)
            {
                if (classes[c].Shares.Count > 0)
                    expected += pixels[c] * pixelArea * Math.Max(0.0, classes[c].Density);
            }
            int cap = Math.Max(1, settings.InstanceCap);
            double keep = expected > cap ? cap / expected : 1.0;

            float minScale = Mathf.Min(settings.MinScale, settings.MaxScale);
            float maxScale = Mathf.Max(settings.MinScale, settings.MaxScale);
            ulong seedSalt = TerreinLabHash.Mix((ulong)settings.Seed) ^ Salt;
            Transform root = model.transform;
            var plants = new List<Plant>();
            int[] perClass = new int[classes.Length];
            int missed = 0;
            bool capped = false, cancelled = false;

            Bounds worldArea = WorldArea(model, x0, y0, x1, y1);
            using (TerreinLabGround ground = TerreinLabGround.Prepare(model, worldArea))
            {
                if (ground.ObjectCount == 0)
                {
                    message = "found no ground objects in " + model.name + " under the area (a " + TerreinLabGround.ClassicTerrainName
                        + " object, or objects with " + TerreinLabProperties.MaptileGroundKey + ").";
                    return false;
                }
                try
                {
                    for (int c = 0; c < classes.Length && !capped && !cancelled; c++)
                    {
                        var cls = classes[c];
                        if (cls.Density <= 0.0 || cls.Shares.Count == 0)
                            continue;
                        double step = 1.0 / Math.Sqrt(cls.Density);
                        long i0 = (long)Math.Floor(x0 / step), i1 = (long)Math.Floor(x1 / step);
                        long j0 = (long)Math.Floor(y0 / step), j1 = (long)Math.Floor(y1 / step);
                        ulong salt = seedSalt ^ TerreinLabHash.Salt("class " + cls.Code);
                        for (long j = j0; j <= j1 && !capped; j++)
                        {
                            if ((j - j0) % 8 == 0 && EditorUtility.DisplayCancelableProgressBar(
                                    "Scatter plants",
                                    (cls.Code == ClassGreen ? "Lawns and verges" : "Unpaved ground") + ": "
                                    + TerreinLabModelSelection.Count(plants.Count) + " plants",
                                    (float)(c + (double)(j - j0) / Math.Max(1, j1 - j0)) / classes.Length))
                            {
                                cancelled = true;
                                break;
                            }
                            for (long i = i0; i <= i1; i++)
                            {
                                // Every number drawn, in this order, whether used or not, so a
                                // change in one choice does not move another.
                                TerreinLabHash hash = TerreinLabHash.AtCell(i, j, salt);
                                double x = (i + hash.NextUnit()) * step;
                                double y = (j + hash.NextUnit()) * step;
                                double keepRoll = hash.NextUnit();
                                double shareRoll = hash.NextUnit();
                                double variantRoll = hash.NextUnit();
                                float yaw = (float)(hash.NextUnit() * 360.0);
                                float scale = Mathf.Lerp(minScale, maxScale, (float)hash.NextUnit());

                                if (x < x0 || x >= x1 || y < y0 || y >= y1)
                                    continue;
                                if (limited)
                                {
                                    double dx = x - centre.RdX, dy = y - centre.RdY;
                                    if (dx * dx + dy * dy > radius * radius)
                                        continue;
                                }
                                if (map.ClassAt(x, y) != cls.Code || keepRoll >= keep)
                                    continue;
                                if (!ground.TryGetGround(model.RdNapToWorld(x, y, model.GroundZOffsetNap), out Vector3 foot))
                                {
                                    missed++;
                                    continue;
                                }

                                plants.Add(new Plant
                                {
                                    Variant = PickVariant(cls.Shares, shareRoll, variantRoll),
                                    Position = root.InverseTransformPoint(foot),
                                    Yaw = yaw,
                                    Scale = scale,
                                    Order = plants.Count,
                                });
                                perClass[c]++;
                                if (plants.Count >= cap)
                                {
                                    capped = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                finally
                {
                    EditorUtility.ClearProgressBar();
                }
            }

            if (cancelled)
            {
                message = "cancelled; nothing was changed.";
                return false;
            }
            if (plants.Count == 0)
            {
                message = "no lawn, verge or unpaved ground with ground below it in the area"
                    + (limited ? " within " + settings.RadiusM + " m of the Scene view pivot" : "") + ".";
                return false;
            }

            BuildChunks(plants, variantBounds, out TerreinLabPlantData.Chunk[] chunks, out float[] instances);

            Undo.IncrementCurrentGroup();
            int group = Undo.GetCurrentGroup();
            Undo.SetCurrentGroupName("Scatter plants");

            int instancingTurnedOn = 0;
            foreach (Material material in materials)
            {
                if (material == null || material.enableInstancing)
                    continue;
                // Graphics refuses to instance with a material that has it off.
                Undo.RecordObject(material, "Enable GPU instancing");
                material.enableInstancing = true;
                EditorUtility.SetDirty(material);
                instancingTurnedOn++;
            }

            string area = string.IsNullOrEmpty(model.AreaName) ? model.name : model.AreaName;
            TerreinLabPlantData data = SaveData(model, area, variants, chunks, instances, out string dataPath);
            TerreinLabPlantField field = PutField(model, data);

            Undo.CollapseUndoOperations(group);
            EditorSceneManager.MarkSceneDirty(model.gameObject.scene);
            SceneView.RepaintAll();

            var summary = new StringBuilder();
            summary.Append("scattered ").Append(TerreinLabModelSelection.Count(plants.Count)).Append(" plants (")
                .Append(TerreinLabModelSelection.Count(perClass[0])).Append(" on lawns and verges, ")
                .Append(TerreinLabModelSelection.Count(perClass[1])).Append(" on unpaved ground)");
            if (limited)
                summary.Append(" within ").Append(settings.RadiusM).Append(" m of the Scene view pivot");
            summary.Append(", ").Append(variants.Count).Append(" variants in ").Append(chunks.Length)
                .Append(" chunks of ").Append(ChunkSizeM).Append(" m, into ").Append(dataPath)
                .Append(", drawn by ").Append(model.name).Append('/').Append(field.name);
            if (keep < 1.0)
                summary.Append(". Thinned to ").Append((keep * 100.0).ToString("0.#", System.Globalization.CultureInfo.InvariantCulture))
                    .Append("% of the density to stay under the cap of ").Append(TerreinLabModelSelection.Count(cap));
            if (capped)
                summary.Append(". Stopped at the cap");
            if (missed > 0)
                summary.Append(". ").Append(TerreinLabModelSelection.Count(missed)).Append(" points had no ground object below them");
            if (instancingTurnedOn > 0)
                summary.Append(". Turned GPU instancing on in ").Append(instancingTurnedOn).Append(" material(s)");
            if (skipped.Count > 0)
                summary.Append(". Left out ").Append(string.Join(", ", skipped));
            summary.Append('.');
            message = summary.ToString();
            return true;
        }

        static bool TryLoadLandCover(string assetPath, TerreinLabModel model, out LandCover map, out string problem)
        {
            map = null;
            byte[] bytes;
            try
            {
                bytes = File.ReadAllBytes(assetPath);
            }
            catch (IOException exception)
            {
                problem = "cannot read " + assetPath + ": " + exception.Message;
                return false;
            }
            catch (UnauthorizedAccessException exception)
            {
                problem = "cannot read " + assetPath + ": " + exception.Message;
                return false;
            }

            // Linear, so nothing converts the class numbers as if they were colours.
            var texture = new Texture2D(2, 2, TextureFormat.RGBA32, false, true);
            try
            {
                if (!texture.LoadImage(bytes, false))
                {
                    problem = assetPath + " is not an image Unity can read.";
                    return false;
                }
                Color32[] pixels = texture.GetPixels32();
                // A single-channel PNG may come in as Alpha8, whose value is in alpha.
                bool alpha = texture.format == TextureFormat.Alpha8;
                var classes = new byte[pixels.Length];
                for (int i = 0; i < pixels.Length; i++)
                    classes[i] = alpha ? pixels[i].a : pixels[i].r;
                map = new LandCover
                {
                    Width = texture.width,
                    Height = texture.height,
                    Classes = classes,
                    XMin = model.BboxRdXMin,
                    YMin = model.BboxRdYMin,
                    XMax = model.BboxRdXMax,
                    YMax = model.BboxRdYMax,
                };
            }
            finally
            {
                Object.DestroyImmediate(texture);
            }
            problem = null;
            return true;
        }

        /// <summary>How many pixels of each of two classes lie in the area.</summary>
        static long[] CountPixels(
            LandCover map, double x0, double y0, double x1, double y1,
            bool limited, RdNapPosition centre, double radius, int first, int second)
        {
            var counts = new long[2];
            int c0 = Math.Max(0, (int)Math.Floor((x0 - map.XMin) / map.PixelWidth));
            int c1 = Math.Min(map.Width - 1, (int)Math.Floor((x1 - map.XMin) / map.PixelWidth));
            int r0 = Math.Max(0, (int)Math.Floor((y0 - map.YMin) / map.PixelHeight));
            int r1 = Math.Min(map.Height - 1, (int)Math.Floor((y1 - map.YMin) / map.PixelHeight));
            for (int row = r0; row <= r1; row++)
            {
                double y = map.YMin + (row + 0.5) * map.PixelHeight;
                for (int column = c0; column <= c1; column++)
                {
                    if (limited)
                    {
                        double x = map.XMin + (column + 0.5) * map.PixelWidth;
                        double dx = x - centre.RdX, dy = y - centre.RdY;
                        if (dx * dx + dy * dy > radius * radius)
                            continue;
                    }
                    int value = map.Classes[row * map.Width + column];
                    if (value == first)
                        counts[0]++;
                    else if (value == second)
                        counts[1]++;
                }
            }
            return counts;
        }

        /// <summary>The area in world space, as tall as anything can be: only X and Z matter.</summary>
        static Bounds WorldArea(TerreinLabModel model, double x0, double y0, double x1, double y1)
        {
            double nap = model.GroundZOffsetNap;
            var bounds = new Bounds(model.RdNapToWorld(x0, y0, nap), Vector3.zero);
            bounds.Encapsulate(model.RdNapToWorld(x1, y0, nap));
            bounds.Encapsulate(model.RdNapToWorld(x0, y1, nap));
            bounds.Encapsulate(model.RdNapToWorld(x1, y1, nap));
            bounds.Expand(new Vector3(1f, 100000f, 1f));
            return bounds;
        }

        static int PickVariant(List<Share> shares, double shareRoll, double variantRoll)
        {
            float total = 0f;
            foreach (Share share in shares)
                total += share.Weight;
            double target = shareRoll * total;
            Share chosen = shares[shares.Count - 1];
            foreach (Share share in shares)
            {
                target -= share.Weight;
                if (target < 0.0)
                {
                    chosen = share;
                    break;
                }
            }
            return chosen.FirstVariant + Math.Min(chosen.VariantCount - 1, (int)(variantRoll * chosen.VariantCount));
        }

        /// <summary>
        /// Sorts the plants into chunks, and within a chunk into runs of one variant, and packs
        /// them as <see cref="TerreinLabPlantData.InstanceStride"/> floats each.
        /// </summary>
        static void BuildChunks(
            List<Plant> plants, List<Bounds> variantBounds,
            out TerreinLabPlantData.Chunk[] chunks, out float[] instances)
        {
            var sorted = new Plant[plants.Count];
            for (int i = 0; i < sorted.Length; i++)
            {
                Plant plant = plants[i];
                plant.ChunkX = Mathf.FloorToInt(plant.Position.x / ChunkSizeM);
                plant.ChunkZ = Mathf.FloorToInt(plant.Position.z / ChunkSizeM);
                sorted[i] = plant;
            }
            Array.Sort(sorted, (a, b) =>
            {
                int order = a.ChunkX.CompareTo(b.ChunkX);
                if (order == 0)
                    order = a.ChunkZ.CompareTo(b.ChunkZ);
                if (order == 0)
                    order = a.Variant.CompareTo(b.Variant);
                // Array.Sort is not stable; the scatter order keeps the asset the same each time.
                return order != 0 ? order : a.Order.CompareTo(b.Order);
            });

            instances = new float[sorted.Length * TerreinLabPlantData.InstanceStride];
            var chunkList = new List<TerreinLabPlantData.Chunk>();
            var runs = new List<int>();
            int start = 0;
            Bounds bounds = default;
            for (int i = 0; i < sorted.Length; i++)
            {
                Plant plant = sorted[i];
                int k = i * TerreinLabPlantData.InstanceStride;
                instances[k] = plant.Position.x;
                instances[k + 1] = plant.Position.y;
                instances[k + 2] = plant.Position.z;
                instances[k + 3] = plant.Yaw;
                instances[k + 4] = plant.Scale;

                // Upright and turned about the vertical, so a box as wide as the plant turned any
                // way round holds it.
                Bounds mesh = variantBounds[plant.Variant];
                float across = (new Vector2(mesh.center.x, mesh.center.z).magnitude
                    + new Vector2(mesh.extents.x, mesh.extents.z).magnitude) * plant.Scale;
                var own = new Bounds(
                    plant.Position + new Vector3(0f, mesh.center.y * plant.Scale, 0f),
                    new Vector3(across, mesh.extents.y * plant.Scale, across) * 2f);

                bool newChunk = i == start;
                if (newChunk)
                    bounds = own;
                else
                    bounds.Encapsulate(own);

                if (runs.Count == 0 || runs[runs.Count - 2] != plant.Variant)
                {
                    runs.Add(plant.Variant);
                    runs.Add(0);
                }
                runs[runs.Count - 1]++;

                bool last = i == sorted.Length - 1
                    || sorted[i + 1].ChunkX != plant.ChunkX || sorted[i + 1].ChunkZ != plant.ChunkZ;
                if (last)
                {
                    chunkList.Add(new TerreinLabPlantData.Chunk(bounds, start, runs.ToArray()));
                    runs.Clear();
                    start = i + 1;
                }
            }
            chunks = chunkList.ToArray();
        }

        /// <summary>
        /// Writes the plants into the asset next to the model's scene, into the one written before
        /// when it is there, so whatever refers to it keeps doing so.
        /// </summary>
        static TerreinLabPlantData SaveData(
            TerreinLabModel model, string area, List<TerreinLabPlantData.Variant> variants,
            TerreinLabPlantData.Chunk[] chunks, float[] instances, out string path)
        {
            Scene scene = model.gameObject.scene;
            string folder = string.IsNullOrEmpty(scene.path) ? FallbackFolder : TerreinLabFolder.FolderOf(scene.path);
            if (!AssetDatabase.IsValidFolder(folder))
                AssetDatabase.CreateFolder(TerreinLabFolder.FolderOf(folder), TerreinLabFolder.FileNameOf(folder));
            string sceneName = string.IsNullOrEmpty(scene.name) ? "Untitled" : scene.name;
            path = TerreinLabFolder.Combine(folder, SafeFileName(sceneName + "_" + area + "_Plants") + ".asset");

            var data = AssetDatabase.LoadAssetAtPath<TerreinLabPlantData>(path);
            if (data == null)
            {
                // Something else of that name: leave it, and write beside it.
                if (AssetDatabase.LoadMainAssetAtPath(path) != null)
                    path = AssetDatabase.GenerateUniqueAssetPath(path);
                data = ScriptableObject.CreateInstance<TerreinLabPlantData>();
                data.SetContents(area, ChunkSizeM, variants.ToArray(), chunks, instances);
                AssetDatabase.CreateAsset(data, path);
            }
            else
            {
                data.SetContents(area, ChunkSizeM, variants.ToArray(), chunks, instances);
                EditorUtility.SetDirty(data);
            }
            AssetDatabase.SaveAssets();
            return data;
        }

        /// <summary>
        /// The field under the model root that draws the plants, made when it is not there, at the
        /// root's own position so the plants' coordinates hold.
        /// </summary>
        static TerreinLabPlantField PutField(TerreinLabModel model, TerreinLabPlantData data)
        {
            Transform existing = TerreinLabModelSelection.FindChild(model.transform, FieldObjectName);
            GameObject holder;
            if (existing == null)
            {
                holder = new GameObject(FieldObjectName);
                holder.transform.SetParent(model.transform, false);
                Undo.RegisterCreatedObjectUndo(holder, "Scatter plants");
            }
            else
            {
                holder = existing.gameObject;
                Undo.RecordObject(holder.transform, "Scatter plants");
                holder.transform.localPosition = Vector3.zero;
                holder.transform.localRotation = Quaternion.identity;
                holder.transform.localScale = Vector3.one;
            }

            var field = holder.GetComponent<TerreinLabPlantField>();
            if (field == null)
                field = Undo.AddComponent<TerreinLabPlantField>(holder);
            // Through the serialized property, so it is undoable and recorded as an override when
            // the model is a prefab instance.
            var serialized = new SerializedObject(field);
            serialized.FindProperty("data").objectReferenceValue = data;
            serialized.ApplyModifiedProperties();
            // The data object may be the same one with new contents; make the field rebuild.
            field.Data = data;
            return field;
        }

        static string SafeFileName(string name)
        {
            var builder = new StringBuilder(name.Length);
            char[] invalid = Path.GetInvalidFileNameChars();
            foreach (char c in name)
                builder.Append(Array.IndexOf(invalid, c) >= 0 || c == '/' || c == '\\' ? '_' : c);
            return builder.ToString();
        }
    }
}
