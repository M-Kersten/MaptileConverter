using System;
using System.Collections.Generic;
using UnityEngine;

namespace TerreinLab
{
    /// <summary>
    /// The plants scattered over one TerreinLab model: which meshes, and where. Written by
    /// <c>Tools/TerreinLab/Scatter plants</c> and drawn by a <see cref="TerreinLabPlantField"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Grass is far too many objects to be GameObjects: a 150 m circle of lawn at two plants a
    /// square metre is tens of thousands of them. So the plants are only data, drawn with GPU
    /// instancing, and the data sits in an asset rather than in the scene, where every one of them
    /// would be written out again with each save of the scene.
    /// </para>
    /// <para>
    /// The plants are grouped in square chunks (32 m by default) so the field can cull them and
    /// pick a level of detail a chunk at a time instead of a plant at a time. Within a chunk they
    /// are grouped by <see cref="Variant"/>, so all the plants of one mesh in one chunk are a
    /// single run that can be handed to the GPU in one piece.
    /// </para>
    /// <para>
    /// A plant is kept as five numbers -- x, y, z in the field's own frame, the turn about the
    /// vertical in degrees, and a uniform scale -- rather than as a <see cref="Matrix4x4"/>. A
    /// scattered plant always stands upright, so the other eleven numbers of a matrix would carry
    /// nothing, and in a text asset every element of an array of structs is written out with the
    /// names of all its fields: sixteen lines a plant instead of five. The field builds the
    /// matrices once when it loads the data, and again only when it is moved.
    /// </para>
    /// </remarks>
    public sealed class TerreinLabPlantData : ScriptableObject
    {
        /// <summary>
        /// How many floats one plant takes in the instance array: x, y, z, the turn about Y in
        /// degrees, and the uniform scale.
        /// </summary>
        public const int InstanceStride = 5;

        /// <summary>
        /// One mesh a plant can be drawn with, at every level of detail: a Megascans
        /// <c>_Var</c>, say, with its <c>LOD0</c> to <c>LOD4</c>.
        /// </summary>
        [Serializable]
        public sealed class Variant
        {
            [SerializeField]
            [Tooltip("What the variant is, for the Inspector and the log.")]
            string name = string.Empty;

            [SerializeField]
            [Tooltip("The mesh at each level of detail, the most detailed first.")]
            Mesh[] lodMeshes = new Mesh[0];

            [SerializeField]
            [Tooltip("The material at each level of detail, in the same order as the meshes.")]
            Material[] lodMaterials = new Material[0];

            [SerializeField]
            [Tooltip("Where the mesh sits in its own model: the transform of the mesh's object relative to the model's root.")]
            Matrix4x4 meshMatrix = Matrix4x4.identity;

            /// <summary>An empty variant. Unity's serializer needs this; use the other constructor.</summary>
            public Variant()
            {
            }

            /// <summary>Creates a variant.</summary>
            /// <param name="name">What the variant is, for the Inspector and the log.</param>
            /// <param name="lodMeshes">The mesh at each level of detail, the most detailed first.</param>
            /// <param name="lodMaterials">The material at each level of detail, as many as there are meshes.</param>
            /// <param name="meshMatrix">
            /// The transform of the mesh's object relative to its model's root. A model file can
            /// keep a turn or an offset on the object rather than in the vertices, and drawing the
            /// bare mesh would lose it; every plant's matrix is multiplied by this one.
            /// </param>
            public Variant(string name, Mesh[] lodMeshes, Material[] lodMaterials, Matrix4x4 meshMatrix)
            {
                if (lodMeshes == null)
                    throw new ArgumentNullException(nameof(lodMeshes));
                if (lodMaterials == null)
                    throw new ArgumentNullException(nameof(lodMaterials));
                if (lodMeshes.Length != lodMaterials.Length)
                    throw new ArgumentException("one material for each mesh", nameof(lodMaterials));
                this.name = name ?? string.Empty;
                this.lodMeshes = (Mesh[])lodMeshes.Clone();
                this.lodMaterials = (Material[])lodMaterials.Clone();
                this.meshMatrix = meshMatrix;
            }

            /// <summary>What the variant is, such as <c>Wild Grass_vdilbaiia Var3</c>.</summary>
            public string Name => name;

            /// <summary>How many levels of detail the variant has.</summary>
            public int LodCount =>
                lodMeshes == null || lodMaterials == null ? 0 : Math.Min(lodMeshes.Length, lodMaterials.Length);

            /// <summary>
            /// The transform of the mesh's object relative to its model's root, applied before
            /// each plant's own position, turn and scale.
            /// </summary>
            public Matrix4x4 MeshMatrix => meshMatrix;

            /// <summary>The mesh at a level of detail, 0 being the most detailed.</summary>
            /// <param name="lod">The level, from 0 to <see cref="LodCount"/> - 1.</param>
            public Mesh GetMesh(int lod)
            {
                return lodMeshes[lod];
            }

            /// <summary>The material at a level of detail, 0 being the most detailed.</summary>
            /// <param name="lod">The level, from 0 to <see cref="LodCount"/> - 1.</param>
            public Material GetMaterial(int lod)
            {
                return lodMaterials[lod];
            }
        }

        /// <summary>
        /// One square of the area: its bounds, and the plants in it as runs of one variant each.
        /// </summary>
        [Serializable]
        public sealed class Chunk
        {
            [SerializeField]
            [Tooltip("What the chunk's plants fill, in the field's own frame.")]
            Bounds bounds;

            [SerializeField]
            [Tooltip("The index of the chunk's first plant in the instance array.")]
            int firstInstance;

            [SerializeField]
            [Tooltip("Pairs of numbers: a variant index and how many plants of it follow.")]
            int[] runs = new int[0];

            /// <summary>An empty chunk. Unity's serializer needs this; use the other constructor.</summary>
            public Chunk()
            {
            }

            /// <summary>Creates a chunk.</summary>
            /// <param name="bounds">What the chunk's plants fill, meshes and all, in the field's own frame.</param>
            /// <param name="firstInstance">The index of the chunk's first plant in the instance array.</param>
            /// <param name="runs">
            /// Pairs of numbers, a variant index and a count: the chunk's plants, from
            /// <paramref name="firstInstance"/> on, in runs of one variant each.
            /// </param>
            public Chunk(Bounds bounds, int firstInstance, int[] runs)
            {
                if (runs == null)
                    throw new ArgumentNullException(nameof(runs));
                if (runs.Length % 2 != 0)
                    throw new ArgumentException("pairs of variant and count", nameof(runs));
                this.bounds = bounds;
                this.firstInstance = firstInstance;
                this.runs = (int[])runs.Clone();
            }

            /// <summary>What the chunk's plants fill, meshes and all, in the field's own frame.</summary>
            public Bounds Bounds => bounds;

            /// <summary>The index of the chunk's first plant in the instance array.</summary>
            public int FirstInstance => firstInstance;

            /// <summary>How many runs of one variant the chunk holds.</summary>
            public int RunCount => runs == null ? 0 : runs.Length / 2;

            /// <summary>The variant of a run, an index into <see cref="TerreinLabPlantData.Variants"/>.</summary>
            /// <param name="run">The run, from 0 to <see cref="RunCount"/> - 1.</param>
            public int RunVariant(int run)
            {
                return runs[2 * run];
            }

            /// <summary>How many plants a run holds.</summary>
            /// <param name="run">The run, from 0 to <see cref="RunCount"/> - 1.</param>
            public int RunLength(int run)
            {
                return runs[2 * run + 1];
            }

            /// <summary>How many plants the chunk holds in all.</summary>
            public int InstanceCount
            {
                get
                {
                    int total = 0;
                    for (int run = 0; run < RunCount; run++)
                        total += RunLength(run);
                    return total;
                }
            }
        }

        [SerializeField]
        [Tooltip("The area the plants were scattered over (\"name\" in metadata.json).")]
        string areaName = string.Empty;

        [SerializeField]
        [Tooltip("The side of a chunk in metres.")]
        float chunkSizeM = 32f;

        [SerializeField]
        Variant[] variants = new Variant[0];

        [SerializeField]
        Chunk[] chunks = new Chunk[0];

        [SerializeField]
        [HideInInspector]
        float[] instances = new float[0];

        [NonSerialized]
        int version;

        /// <summary>The area the plants were scattered over, as <c>name</c> in <c>metadata.json</c>.</summary>
        public string AreaName => areaName;

        /// <summary>The side of a chunk in metres.</summary>
        public float ChunkSizeM => chunkSizeM;

        /// <summary>The meshes the plants are drawn with.</summary>
        public IReadOnlyList<Variant> Variants => variants ?? Array.Empty<Variant>();

        /// <summary>The squares of the area, each with its plants.</summary>
        public IReadOnlyList<Chunk> Chunks => chunks ?? Array.Empty<Chunk>();

        /// <summary>How many plants there are in all.</summary>
        public int InstanceCount => instances == null ? 0 : instances.Length / InstanceStride;

        /// <summary>
        /// Goes up whenever the contents change, so a <see cref="TerreinLabPlantField"/> knows to
        /// rebuild what it drew from them.
        /// </summary>
        public int Version => version;

        /// <summary>
        /// Replaces everything the asset holds. The scatter tool calls this.
        /// </summary>
        /// <param name="area">The area name.</param>
        /// <param name="chunkSize">The side of a chunk in metres.</param>
        /// <param name="newVariants">The meshes the plants are drawn with.</param>
        /// <param name="newChunks">
        /// The chunks, whose runs together cover the instance array once, each run naming one of
        /// <paramref name="newVariants"/>.
        /// </param>
        /// <param name="newInstances">
        /// <see cref="InstanceStride"/> floats a plant: x, y, z in the field's own frame, the turn
        /// about Y in degrees, and the uniform scale.
        /// </param>
        /// <exception cref="ArgumentException">A chunk points outside the variants or the instances.</exception>
        public void SetContents(
            string area, float chunkSize, Variant[] newVariants, Chunk[] newChunks, float[] newInstances)
        {
            if (newVariants == null)
                throw new ArgumentNullException(nameof(newVariants));
            if (newChunks == null)
                throw new ArgumentNullException(nameof(newChunks));
            if (newInstances == null)
                throw new ArgumentNullException(nameof(newInstances));
            if (newInstances.Length % InstanceStride != 0)
                throw new ArgumentException("not a whole number of plants", nameof(newInstances));

            // Checked here, once, so the field can trust every index it reads while drawing.
            int count = newInstances.Length / InstanceStride;
            foreach (Chunk chunk in newChunks)
            {
                if (chunk == null)
                    throw new ArgumentException("a chunk is missing", nameof(newChunks));
                int end = chunk.FirstInstance;
                for (int run = 0; run < chunk.RunCount; run++)
                {
                    int variant = chunk.RunVariant(run);
                    if (variant < 0 || variant >= newVariants.Length || newVariants[variant] == null)
                        throw new ArgumentException("a run names a variant that is not there", nameof(newChunks));
                    if (chunk.RunLength(run) < 0)
                        throw new ArgumentException("a run of fewer than no plants", nameof(newChunks));
                    end += chunk.RunLength(run);
                }
                if (chunk.FirstInstance < 0 || end > count)
                    throw new ArgumentException("a chunk reaches past the plants", nameof(newChunks));
            }

            areaName = area ?? string.Empty;
            chunkSizeM = chunkSize;
            variants = (Variant[])newVariants.Clone();
            chunks = (Chunk[])newChunks.Clone();
            instances = (float[])newInstances.Clone();
            version++;
        }

        /// <summary>
        /// The position, turn and scale of one plant in the field's own frame, without its
        /// variant's <see cref="Variant.MeshMatrix"/>.
        /// </summary>
        /// <param name="instance">The plant, from 0 to <see cref="InstanceCount"/> - 1.</param>
        public Matrix4x4 GetInstanceMatrix(int instance)
        {
            int i = instance * InstanceStride;
            float scale = instances[i + 4];
            return Matrix4x4.TRS(
                new Vector3(instances[i], instances[i + 1], instances[i + 2]),
                Quaternion.Euler(0f, instances[i + 3], 0f),
                new Vector3(scale, scale, scale));
        }

        /// <summary>The position of one plant's foot in the field's own frame.</summary>
        /// <param name="instance">The plant, from 0 to <see cref="InstanceCount"/> - 1.</param>
        public Vector3 GetInstancePosition(int instance)
        {
            int i = instance * InstanceStride;
            return new Vector3(instances[i], instances[i + 1], instances[i + 2]);
        }

        void OnEnable()
        {
            version++;
        }

        void OnValidate()
        {
            // An edit in the Inspector, or an undo: whatever was built from the old contents is stale.
            version++;
        }
    }
}
