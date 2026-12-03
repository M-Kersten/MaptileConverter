using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

namespace TerreinLab.Importing
{
    /// <summary>
    /// Puts a SpeedTree in the place of every tree in <c>trees.json</c>, chosen by a
    /// <see cref="TerreinLabTreePalette"/> and sized to the tree's measured height and crown.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The FBX carries every tree as a crude blob, good for a map and poor for a camera. The trees
    /// themselves -- position, ground height, height, crown, setting -- are in <c>trees.json</c>
    /// beside the FBX, so the SpeedTrees are placed from that rather than from the blobs, and the
    /// blob groups are switched off, not deleted: switch them back on to compare.
    /// </para>
    /// <para>
    /// Everything random about a tree -- its species, its variant, its turn -- comes from a hash
    /// of its RD position (<see cref="TerreinLabHash"/>), so placing the trees again, over a
    /// different radius or after the area was rebuilt, gives every tree that is still there the
    /// same look. A shot set up yesterday still frames the same oak.
    /// </para>
    /// </remarks>
    internal static class TerreinLabTreePlacer
    {
        /// <summary>The child of the model root the SpeedTrees are put under.</summary>
        public const string ContainerName = "Trees_SpeedTree";

        /// <summary>Where the default palette is made when there is none yet.</summary>
        public const string DefaultPalettePath = "Assets/TerreinLab/TreePalette.asset";

        /// <summary>The extension of a SpeedTree 8 asset, which Unity imports as a prefab of its own.</summary>
        public const string SpeedTreeExtension = ".st";

        /// <summary>
        /// How far the crown may be stretched or squeezed across to fit the measured crown, as a
        /// fraction: more and the leaves and billboards visibly distort.
        /// </summary>
        public const float CrownFitLimit = 0.25f;

        // A sapling blown up to forty metres, or an oak shrunk to one, looks wrong whatever the
        // numbers say; the palette's height rules should keep it from coming to that.
        const float MinScale = 0.2f;
        const float MaxScale = 5f;

        static readonly ulong Salt = TerreinLabHash.Salt("TerreinLab.trees");

        /// <summary>What the Place trees window asks for.</summary>
        public struct Options
        {
            /// <summary>The palette, or null for the default one.</summary>
            public TerreinLabTreePalette Palette;

            /// <summary>Only trees within this many metres of the Scene view pivot; 0 for the whole area.</summary>
            public float RadiusM;

            /// <summary>Leave out the trees found in the height model but not in the BGT register.</summary>
            public bool SkipDetected;

            /// <summary>Stretch or squeeze each crown across, by up to <see cref="CrownFitLimit"/>, toward the measured crown.</summary>
            public bool FitCrownWidth;
        }

        /// <summary>One tree from <c>trees.json</c>.</summary>
        internal struct TreeRecord
        {
            public double X;
            public double Y;
            public double GroundNap;
            public double HeightM;
            public double CrownRadiusM;
            public bool Detected;
            public string Setting;
        }

        /// <summary>The SpeedTree assets of the project, found by name, measured once each.</summary>
        sealed class SpeedTreeLibrary
        {
            public sealed class Entry
            {
                public string Name;
                public GameObject Prefab;
                public float Height;
                public float Width;
            }

            // Null for a name that was looked for and not found, so it is looked for only once.
            readonly Dictionary<string, Entry> entries = new Dictionary<string, Entry>(StringComparer.OrdinalIgnoreCase);

            public readonly SortedSet<string> Missing = new SortedSet<string>(StringComparer.OrdinalIgnoreCase);

            public Entry Resolve(string name)
            {
                if (!entries.TryGetValue(name, out Entry entry))
                {
                    entry = Load(name);
                    entries[name] = entry;
                }
                return entry;
            }

            Entry Load(string name)
            {
                var paths = new List<string>();
                foreach (string guid in AssetDatabase.FindAssets(name))
                {
                    string path = AssetDatabase.GUIDToAssetPath(guid);
                    if (path.EndsWith(SpeedTreeExtension, StringComparison.OrdinalIgnoreCase)
                        && string.Equals(Path.GetFileNameWithoutExtension(path), name, StringComparison.OrdinalIgnoreCase))
                        paths.Add(path);
                }
                if (paths.Count == 0)
                {
                    Missing.Add(name);
                    return null;
                }
                // The same copy every time when the project holds the library twice.
                paths.Sort(StringComparer.Ordinal);
                var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(paths[0]);
                if (prefab == null || !Measure(prefab, out float height, out float width))
                {
                    Missing.Add(name + " (" + paths[0] + " has no mesh to measure; is it imported?)");
                    return null;
                }
                return new Entry { Name = name, Prefab = prefab, Height = height, Width = width };
            }
        }

        /// <summary>The default palette, made at <see cref="DefaultPalettePath"/> when it is not there yet.</summary>
        public static TerreinLabTreePalette LoadOrCreateDefaultPalette()
        {
            var palette = AssetDatabase.LoadAssetAtPath<TerreinLabTreePalette>(DefaultPalettePath);
            if (palette != null)
                return palette;

            string folder = TerreinLabFolder.FolderOf(DefaultPalettePath);
            if (!AssetDatabase.IsValidFolder(folder))
                AssetDatabase.CreateFolder(TerreinLabFolder.FolderOf(folder), TerreinLabFolder.FileNameOf(folder));
            palette = ScriptableObject.CreateInstance<TerreinLabTreePalette>();
            palette.ResetToDefault();
            AssetDatabase.CreateAsset(palette, DefaultPalettePath);
            AssetDatabase.SaveAssets();
            Debug.Log("TerreinLab: made the default tree palette, " + DefaultPalettePath + ".", palette);
            return palette;
        }

        /// <summary>Reads <c>trees.json</c>.</summary>
        /// <param name="assetPath">Its asset path.</param>
        /// <param name="trees">The trees, in the order of the file.</param>
        /// <param name="problem">Why it could not be read, or null.</param>
        public static bool TryReadTrees(string assetPath, out List<TreeRecord> trees, out string problem)
        {
            trees = new List<TreeRecord>();
            string text;
            try
            {
                text = File.ReadAllText(assetPath, Encoding.UTF8);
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

            if (!MiniJson.TryParse(text, out object root, out string error))
            {
                problem = assetPath + " is not JSON: " + error;
                return false;
            }
            if (!(root is Dictionary<string, object> document)
                || !document.TryGetValue("trees", out object list)
                || !(list is List<object> records))
            {
                problem = assetPath + " has no \"trees\" list";
                return false;
            }

            foreach (object item in records)
            {
                if (!(item is Dictionary<string, object> record))
                    continue;
                trees.Add(new TreeRecord
                {
                    X = Number(record, "x"),
                    Y = Number(record, "y"),
                    GroundNap = Number(record, "ground_z_nap"),
                    HeightM = Number(record, "height_m"),
                    CrownRadiusM = Number(record, "crown_radius_m"),
                    Detected = record.TryGetValue("detected", out object detected) && Truthy(detected),
                    // Missing from a trees.json written before the pipeline knew settings.
                    Setting = record.TryGetValue("setting", out object setting) ? setting as string : null,
                });
            }
            problem = null;
            return true;
        }

        /// <summary>
        /// Places the SpeedTrees for a model, replacing any placed before, as one undoable step.
        /// </summary>
        /// <param name="model">The model.</param>
        /// <param name="options">What the window asked for.</param>
        /// <param name="message">What was done, or why nothing was.</param>
        /// <returns>True when the trees were placed.</returns>
        public static bool Place(TerreinLabModel model, Options options, out string message)
        {
            if (model == null)
            {
                message = "select a TerreinLab model, or anything in one, in the Hierarchy.";
                return false;
            }
            TerreinLabTreePalette palette = options.Palette != null ? options.Palette : LoadOrCreateDefaultPalette();
            if (!TerreinLabModelSelection.TryFindFile(model, TerreinLabNames.TreesFile, out string path, out string problem)
                || !TryReadTrees(path, out List<TreeRecord> trees, out problem))
            {
                message = problem;
                return false;
            }

            RdNapPosition centre = default;
            bool limited = options.RadiusM > 0f;
            if (limited && !TerreinLabModelSelection.TryGetSceneViewPivot(model, out centre))
            {
                message = "open a Scene view to place trees around its pivot, or set the radius to 0 for the whole area.";
                return false;
            }
            double radiusSquared = (double)options.RadiusM * options.RadiusM;

            Undo.IncrementCurrentGroup();
            int group = Undo.GetCurrentGroup();
            Undo.SetCurrentGroupName("Place SpeedTree trees");

            Transform previous = TerreinLabModelSelection.FindChild(model.transform, ContainerName);
            if (previous != null)
                Undo.DestroyObjectImmediate(previous.gameObject);

            var container = new GameObject(ContainerName);
            container.transform.SetParent(model.transform, false);

            var library = new SpeedTreeLibrary();
            var perSpecies = new Dictionary<string, int>(StringComparer.Ordinal);
            int placed = 0, outside = 0, skippedDetected = 0, unplaceable = 0, noSpecies = 0;
            bool cancelled = false;
            try
            {
                for (int i = 0; i < trees.Count; i++)
                {
                    if (i % 50 == 0 && EditorUtility.DisplayCancelableProgressBar(
                            "Place trees",
                            TerreinLabModelSelection.Count(i) + " of " + TerreinLabModelSelection.Count(trees.Count) + " trees",
                            (float)i / trees.Count))
                    {
                        cancelled = true;
                        break;
                    }

                    TreeRecord tree = trees[i];
                    if (double.IsNaN(tree.X) || double.IsNaN(tree.Y) || double.IsNaN(tree.GroundNap))
                    {
                        unplaceable++;
                        continue;
                    }
                    if (options.SkipDetected && tree.Detected)
                    {
                        skippedDetected++;
                        continue;
                    }
                    if (limited)
                    {
                        double dx = tree.X - centre.RdX, dy = tree.Y - centre.RdY;
                        if (dx * dx + dy * dy > radiusSquared)
                        {
                            outside++;
                            continue;
                        }
                    }

                    // Always drawn in this order, whatever is used, so a change to one choice
                    // does not shift the numbers of another.
                    TerreinLabHash hash = TerreinLabHash.AtRd(tree.X, tree.Y, Salt);
                    double speciesRoll = hash.NextUnit();
                    float yaw = (float)(hash.NextUnit() * 360.0);

                    string setting = string.IsNullOrEmpty(tree.Setting) ? palette.FallbackSetting : tree.Setting;
                    float height = tree.HeightM > 0.0 ? (float)tree.HeightM : palette.UnknownHeightM;
                    float crown = tree.CrownRadiusM > 0.0 ? (float)(2.0 * tree.CrownRadiusM) : float.NaN;
                    SpeedTreeLibrary.Entry species = Choose(palette, library, setting, height, crown / height, speciesRoll);
                    if (species == null)
                    {
                        noSpecies++;
                        continue;
                    }

                    // Uniform to the measured height; then across, within limits, toward the crown.
                    float scale = Mathf.Clamp(height / species.Height, MinScale, MaxScale);
                    float across = scale;
                    if (options.FitCrownWidth && !float.IsNaN(crown) && species.Width > 0.01f)
                    {
                        float fit = crown / (species.Width * scale);
                        across = scale * Mathf.Clamp(fit, 1f - CrownFitLimit, 1f + CrownFitLimit);
                    }

                    var instance = (GameObject)PrefabUtility.InstantiatePrefab(species.Prefab, container.transform);
                    Transform t = instance.transform;
                    t.position = model.RdNapToWorld(tree.X, tree.Y, tree.GroundNap);
                    t.rotation = container.transform.rotation * Quaternion.Euler(0f, yaw, 0f);
                    t.localScale = new Vector3(across, scale, across);

                    placed++;
                    perSpecies.TryGetValue(species.Name, out int n);
                    perSpecies[species.Name] = n + 1;
                }
            }
            catch
            {
                Object.DestroyImmediate(container);
                Undo.RevertAllDownToGroup(group);
                throw;
            }
            finally
            {
                EditorUtility.ClearProgressBar();
            }

            if (cancelled)
            {
                // The new trees were never recorded; the old ones come back with the revert.
                Object.DestroyImmediate(container);
                Undo.RevertAllDownToGroup(group);
                message = "cancelled; nothing was changed.";
                return false;
            }

            Undo.RegisterCreatedObjectUndo(container, "Place SpeedTree trees");

            // Off rather than deleted, so the blobs can be switched back on to compare.
            var hidden = new List<string>();
            foreach (string name in new[] { TerreinLabNames.RegisteredTreesGroup, TerreinLabNames.DetectedTreesGroup })
            {
                foreach (GameObject blobs in TerreinLabModelSelection.FindAllNamed(model.transform, name))
                {
                    if (!blobs.activeSelf)
                        continue;
                    Undo.RecordObject(blobs, "Hide the FBX trees");
                    blobs.SetActive(false);
                    hidden.Add(name);
                }
            }

            bool addedWind = EnsureWindZone(model);
            Undo.CollapseUndoOperations(group);
            EditorSceneManager.MarkSceneDirty(model.gameObject.scene);

            if (library.Missing.Count > 0)
            {
                Debug.LogWarning(
                    "TerreinLab: these SpeedTree species in " + palette.name + " are not in the project and were "
                    + "left out: " + string.Join(", ", library.Missing) + ".",
                    palette);
            }

            var summary = new StringBuilder();
            summary.Append("placed ").Append(TerreinLabModelSelection.Count(placed)).Append(" SpeedTree trees under ")
                .Append(model.name).Append('/').Append(ContainerName).Append(" from ")
                .Append(TerreinLabModelSelection.Count(trees.Count)).Append(" in ").Append(TerreinLabNames.TreesFile);
            var left = new List<string>();
            if (outside > 0)
                left.Add(TerreinLabModelSelection.Count(outside) + " further than " + options.RadiusM + " m from the Scene view pivot");
            if (skippedDetected > 0)
                left.Add(TerreinLabModelSelection.Count(skippedDetected) + " detected trees skipped");
            if (noSpecies > 0)
                left.Add(TerreinLabModelSelection.Count(noSpecies) + " with no species the palette could find");
            if (unplaceable > 0)
                left.Add(TerreinLabModelSelection.Count(unplaceable) + " without a position");
            if (left.Count > 0)
                summary.Append(" (").Append(string.Join("; ", left)).Append(')');
            summary.Append(". Species: ").Append(string.Join(", ", perSpecies
                .OrderByDescending(pair => pair.Value)
                .ThenBy(pair => pair.Key, StringComparer.Ordinal)
                .Select(pair => pair.Key + " x" + pair.Value)));
            if (hidden.Count > 0)
                summary.Append(". Switched off ").Append(string.Join(", ", hidden.Distinct()));
            if (addedWind)
                summary.Append(". Added a WindZone, as SpeedTree wind needs one");
            summary.Append('.');
            message = summary.ToString();
            return true;
        }

        /// <summary>
        /// The species for a tree: the first rule that matches it and has a species the project
        /// holds, then a weighted pick among that rule's species.
        /// </summary>
        static SpeedTreeLibrary.Entry Choose(
            TerreinLabTreePalette palette,
            SpeedTreeLibrary library,
            string setting,
            float height,
            float crownRatio,
            double roll)
        {
            var candidates = new List<SpeedTreeLibrary.Entry>();
            var weights = new List<float>();
            foreach (TerreinLabTreePalette.Rule rule in palette.Rules)
            {
                if (rule == null || rule.species == null || !rule.Matches(setting, height, crownRatio))
                    continue;
                candidates.Clear();
                weights.Clear();
                float total = 0f;
                foreach (TerreinLabTreePalette.Species species in rule.species)
                {
                    if (species == null || species.weight <= 0f || string.IsNullOrWhiteSpace(species.name))
                        continue;
                    SpeedTreeLibrary.Entry entry = library.Resolve(species.name.Trim());
                    if (entry == null)
                        continue;
                    candidates.Add(entry);
                    weights.Add(species.weight);
                    total += species.weight;
                }
                // A rule whose species are all missing passes the tree on to the next rule.
                if (candidates.Count == 0)
                    continue;

                double target = roll * total;
                for (int i = 0; i < candidates.Count; i++)
                {
                    target -= weights[i];
                    if (target < 0.0)
                        return candidates[i];
                }
                return candidates[candidates.Count - 1];
            }
            return null;
        }

        /// <summary>
        /// The height of a SpeedTree prefab above its pivot, and its width across, at scale 1:
        /// the meshes of its most detailed level, or of everything when it has no LOD Group.
        /// </summary>
        /// <remarks>
        /// From the meshes' own bounds rather than <see cref="Renderer.bounds"/>, which is empty on
        /// an asset that is not in a scene.
        /// </remarks>
        static bool Measure(GameObject prefab, out float height, out float width)
        {
            height = 0f;
            width = 0f;
            Renderer[] renderers = null;
            LODGroup lodGroup = prefab.GetComponentInChildren<LODGroup>(true);
            if (lodGroup != null)
            {
                LOD[] lods = lodGroup.GetLODs();
                if (lods.Length > 0)
                    renderers = lods[0].renderers;
            }
            if (renderers == null || renderers.Length == 0)
                renderers = prefab.GetComponentsInChildren<Renderer>(true);

            Matrix4x4 toRoot = prefab.transform.worldToLocalMatrix;
            bool any = false;
            Bounds total = default;
            foreach (Renderer renderer in renderers)
            {
                if (renderer == null)
                    continue;
                Mesh mesh = null;
                var filter = renderer.GetComponent<MeshFilter>();
                if (filter != null)
                    mesh = filter.sharedMesh;
                else if (renderer is SkinnedMeshRenderer skinned)
                    mesh = skinned.sharedMesh;
                if (mesh == null)
                    continue;
                Bounds bounds = TerreinLabModelSelection.TransformBounds(
                    toRoot * renderer.transform.localToWorldMatrix, mesh.bounds);
                if (any)
                    total.Encapsulate(bounds);
                else
                    total = bounds;
                any = true;
            }
            if (!any)
                return false;

            // A tree stands on its pivot; roots below it are not part of its height.
            height = total.max.y > 0.01f ? total.max.y : total.size.y;
            width = (total.size.x + total.size.z) * 0.5f;
            return height > 0.01f;
        }

        /// <summary>
        /// Adds a WindZone to the model's scene when no open scene has one: SpeedTree's wind does
        /// nothing without one, and the trees stand frozen.
        /// </summary>
        /// <returns>True when one was added.</returns>
        static bool EnsureWindZone(TerreinLabModel model)
        {
            for (int i = 0; i < SceneManager.sceneCount; i++)
            {
                Scene scene = SceneManager.GetSceneAt(i);
                if (!scene.isLoaded)
                    continue;
                foreach (GameObject root in scene.GetRootGameObjects())
                {
                    if (root.GetComponentInChildren<WindZone>(true) != null)
                        return false;
                }
            }

            var wind = new GameObject("WindZone");
            SceneManager.MoveGameObjectToScene(wind, model.gameObject.scene);
            // Blowing toward the north-east: the prevailing south-westerly. A breeze, not a storm,
            // which a trailer can turn up.
            wind.transform.rotation = model.transform.rotation * Quaternion.Euler(0f, 45f, 0f);
            var zone = wind.AddComponent<WindZone>();
            zone.mode = WindZoneMode.Directional;
            zone.windMain = 0.5f;
            zone.windTurbulence = 0.3f;
            zone.windPulseMagnitude = 0.3f;
            zone.windPulseFrequency = 0.05f;
            Undo.RegisterCreatedObjectUndo(wind, "Add a WindZone");
            return true;
        }

        static double Number(Dictionary<string, object> record, string key)
        {
            return record.TryGetValue(key, out object value) && value is double number ? number : double.NaN;
        }

        static bool Truthy(object value)
        {
            switch (value)
            {
                case bool flag:
                    return flag;
                case double number:
                    return number != 0.0;
                default:
                    return false;
            }
        }
    }
}
