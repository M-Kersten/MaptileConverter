using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEngine;

namespace TerreinLab.Importing
{
    /// <summary>
    /// One Megascans plant to scatter: its folder, and how much of it goes on each surface.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A Megascans 3D plant arrives as a folder such as <c>Wild Grass_vdilbaiia</c> holding
    /// <c>Models/Wild Grass_LOD0_Var1_vdilbaiia.fbx</c> to <c>LOD4</c> for each <c>VarN</c>, and
    /// <c>Materials/Wild Grass_vdilbaiia.mat</c>, with a <c>_Billboard.mat</c> beside it. Each
    /// <c>Var</c> becomes one <see cref="TerreinLabPlantData.Variant"/>, its <c>LOD</c> files its
    /// levels of detail.
    /// </para>
    /// <para>
    /// The last level of a Megascans plant is often a billboard, a few cards textured from the
    /// billboard atlas rather than the plant's own; drawn with the plant's material it would show
    /// a scrap of the wrong texture. So when a <c>_Billboard</c> material is there and the last
    /// level has under a quarter of the triangles of the one before, the last level gets the
    /// billboard material.
    /// </para>
    /// </remarks>
    [Serializable]
    internal sealed class TerreinLabPlantPrototype
    {
        /// <summary>
        /// The Megascans plants found by <see cref="FindInProject"/>, by the start of their folder
        /// name, with how much of each goes on lawns and verges and on unpaved ground. Lawns are
        /// mostly wild grass and meadow grass; unpaved ground is sparse groundcover and weeds.
        /// </summary>
        public static readonly (string Prefix, float Green, float Unpaved)[] Known =
        {
            ("Wild Grass", 1f, 0.4f),
            ("Rough Meadow Grass", 0.6f, 0.5f),
            ("Basket Grass", 0.15f, 0.2f),
            ("Red Fountain Grass", 0.03f, 0.15f),
            ("Nordic Coastal Groundcover", 0.1f, 1f),
        };

        static readonly Regex LodVar = new Regex(
            @"_LOD(?<lod>\d+)_Var(?<var>\d+)(_|$)", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

        const string BillboardSuffix = "_Billboard";

        [Tooltip("The plant's Megascans folder, which holds Models/ and Materials/.")]
        public string folder = string.Empty;

        [Tooltip("Scatter this plant.")]
        public bool enabled = true;

        [Min(0f)]
        [Tooltip("How much of this plant goes on lawns and verges, relative to the other plants.")]
        public float greenWeight = 1f;

        [Min(0f)]
        [Tooltip("How much of this plant goes on unpaved ground, relative to the other plants.")]
        public float unpavedWeight;

        /// <summary>The folder's name, such as <c>Wild Grass_vdilbaiia</c>.</summary>
        public string DisplayName => TerreinLabFolder.FileNameOf(folder);

        /// <summary>
        /// Every Megascans plant folder in the project whose name starts with one of the
        /// <see cref="Known"/> plants, with that plant's weights.
        /// </summary>
        public static List<TerreinLabPlantPrototype> FindInProject()
        {
            var found = new List<TerreinLabPlantPrototype>();
            var pending = new Stack<string>();
            pending.Push("Assets");
            while (pending.Count > 0)
            {
                string current = pending.Pop();
                foreach (string sub in AssetDatabase.GetSubFolders(current))
                {
                    string name = TerreinLabFolder.FileNameOf(sub);
                    bool matched = false;
                    foreach (var known in Known)
                    {
                        if (!name.StartsWith(known.Prefix, StringComparison.OrdinalIgnoreCase))
                            continue;
                        found.Add(new TerreinLabPlantPrototype
                        {
                            folder = sub,
                            greenWeight = known.Green,
                            unpavedWeight = known.Unpaved,
                        });
                        matched = true;
                        break;
                    }
                    // A plant's own Models/ and Textures/ hold no other plants.
                    if (!matched)
                        pending.Push(sub);
                }
            }
            found.Sort((a, b) => string.CompareOrdinal(a.folder, b.folder));
            return found;
        }

        /// <summary>
        /// The plant's variants with their levels of detail, ready to draw.
        /// </summary>
        /// <param name="maxVariants">
        /// The most variants to take, the lowest numbered first. Each variant at each level of
        /// detail is a draw call of its own every frame, and a lawn does not need twenty-six kinds
        /// of tuft to look varied.
        /// </param>
        /// <param name="materials">The materials used, so the caller can turn instancing on in them.</param>
        /// <param name="problem">Why there are none, or null.</param>
        /// <returns>The variants, possibly none.</returns>
        public List<TerreinLabPlantData.Variant> LoadVariants(
            int maxVariants, ICollection<Material> materials, out string problem)
        {
            var variants = new List<TerreinLabPlantData.Variant>();
            if (string.IsNullOrEmpty(folder) || !AssetDatabase.IsValidFolder(folder))
            {
                problem = "folder " + folder + " is not in the project";
                return variants;
            }

            // Variant number to level of detail to file.
            var files = new SortedDictionary<int, SortedDictionary<int, string>>();
            foreach (string guid in AssetDatabase.FindAssets("t:Model", new[] { folder }))
            {
                string path = AssetDatabase.GUIDToAssetPath(guid);
                Match match = LodVar.Match(System.IO.Path.GetFileNameWithoutExtension(path));
                if (!match.Success)
                    continue;
                int variant = int.Parse(match.Groups["var"].Value, CultureInfo.InvariantCulture);
                int lod = int.Parse(match.Groups["lod"].Value, CultureInfo.InvariantCulture);
                if (!files.TryGetValue(variant, out var lods))
                    files[variant] = lods = new SortedDictionary<int, string>();
                lods[lod] = path;
            }
            if (files.Count == 0)
            {
                problem = "no _LOD<n>_Var<n> models in " + folder;
                return variants;
            }

            FindMaterials(out Material main, out Material billboard);
            if (main == null)
            {
                problem = "no material in " + folder;
                return variants;
            }

            foreach (var pair in files)
            {
                if (variants.Count >= Math.Max(1, maxVariants))
                    break;
                var meshes = new List<Mesh>();
                Matrix4x4 meshMatrix = Matrix4x4.identity;
                // Levels from 0 up, stopping at the first gap.
                for (int lod = 0; pair.Value.TryGetValue(lod, out string path); lod++)
                {
                    if (!TryLoadMesh(path, out Mesh mesh, out Matrix4x4 matrix))
                        break;
                    if (lod == 0)
                        meshMatrix = matrix;
                    meshes.Add(mesh);
                }
                if (meshes.Count == 0)
                    continue;

                var lodMaterials = new Material[meshes.Count];
                for (int i = 0; i < lodMaterials.Length; i++)
                    lodMaterials[i] = main;
                if (billboard != null && meshes.Count >= 2
                    && Triangles(meshes[meshes.Count - 1]) * 4 <= Triangles(meshes[meshes.Count - 2]))
                    lodMaterials[lodMaterials.Length - 1] = billboard;
                foreach (Material material in lodMaterials)
                {
                    if (!materials.Contains(material))
                        materials.Add(material);
                }

                variants.Add(new TerreinLabPlantData.Variant(
                    DisplayName + " Var" + pair.Key.ToString(CultureInfo.InvariantCulture),
                    meshes.ToArray(),
                    lodMaterials,
                    meshMatrix));
            }
            problem = variants.Count == 0 ? "no model in " + folder + " has a mesh" : null;
            return variants;
        }

        void FindMaterials(out Material main, out Material billboard)
        {
            main = null;
            billboard = null;
            var paths = new List<string>();
            foreach (string guid in AssetDatabase.FindAssets("t:Material", new[] { folder }))
                paths.Add(AssetDatabase.GUIDToAssetPath(guid));
            paths.Sort(StringComparer.Ordinal);
            foreach (string path in paths)
            {
                string name = System.IO.Path.GetFileNameWithoutExtension(path);
                var material = AssetDatabase.LoadAssetAtPath<Material>(path);
                if (material == null)
                    continue;
                if (name.EndsWith(BillboardSuffix, StringComparison.OrdinalIgnoreCase))
                {
                    if (billboard == null)
                        billboard = material;
                }
                // The one named after the folder, else the first that is not the billboard.
                else if (main == null || string.Equals(name, DisplayName, StringComparison.OrdinalIgnoreCase))
                {
                    main = material;
                }
            }
        }

        /// <summary>
        /// The first mesh in a model file, and where its object sits relative to the file's root.
        /// </summary>
        static bool TryLoadMesh(string path, out Mesh mesh, out Matrix4x4 matrix)
        {
            mesh = null;
            matrix = Matrix4x4.identity;
            var model = AssetDatabase.LoadAssetAtPath<GameObject>(path);
            if (model == null)
                return false;
            foreach (MeshFilter filter in model.GetComponentsInChildren<MeshFilter>(true))
            {
                if (filter.sharedMesh == null)
                    continue;
                mesh = filter.sharedMesh;
                matrix = model.transform.worldToLocalMatrix * filter.transform.localToWorldMatrix;
                return true;
            }
            return false;
        }

        static long Triangles(Mesh mesh)
        {
            // Index counts are known without Read/Write on.
            long indices = 0;
            for (int i = 0; i < mesh.subMeshCount; i++)
                indices += mesh.GetIndexCount(i);
            return indices / 3;
        }
    }
}
