using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace TerreinLab
{
    /// <summary>
    /// Draws the plants of a <see cref="TerreinLabPlantData"/> with GPU instancing: in the Scene
    /// view, in Play mode, and in whatever the Recorder or a Timeline renders.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <c>Tools/TerreinLab/Scatter plants</c> puts this on a child of the model root with the data
    /// it wrote. The plants are stored in this object's own frame, so moving the model moves them.
    /// </para>
    /// <para>
    /// <b>Why it draws per camera.</b> Instanced meshes drawn through <see cref="Graphics"/> are
    /// not objects in the scene: they are drawn once, for the frame in which the call was made.
    /// Called from <c>Update</c> with no camera, they would reach only the cameras that render
    /// after that <c>Update</c> in the same frame. In Play mode that is every camera, but in Edit
    /// mode the Scene and Game views repaint without the player loop running -- orbiting the Scene
    /// view, scrubbing a Timeline -- and the plants would flicker or vanish. One call would also
    /// cull and pick the level of detail for one camera only, so the Scene view would show grass
    /// culled to the game camera's view.
    /// </para>
    /// <para>
    /// So the field draws in the moment before each camera renders, for that camera alone, culled
    /// and detailed for that camera: <see cref="RenderPipelineManager.beginCameraRendering"/> under
    /// a scriptable render pipeline such as URP or HDRP, and <see cref="Camera.onPreCull"/> under
    /// the built-in one. Both live in <c>UnityEngine.CoreModule</c>, so the runtime assembly still
    /// references no package. The Recorder and Timeline render through the same cameras, so they
    /// get the plants too, at every sub-frame of an accumulated render.
    /// </para>
    /// <para>
    /// Chunks behind the camera or past <see cref="MaxDrawDistance"/> are skipped. The level of
    /// detail is picked per chunk from its distance as a 60 degree camera would see it, so a
    /// long lens keeps the detail of a close shot; <see cref="QualitySettings.lodBias"/> scales it
    /// as it scales every LOD Group. Only the most detailed level casts shadows.
    /// </para>
    /// </remarks>
    [ExecuteAlways]
    [DisallowMultipleComponent]
    [AddComponentMenu("TerreinLab/TerreinLab Plant Field")]
    public sealed class TerreinLabPlantField : MonoBehaviour
    {
        /// <summary>The most instances one draw call takes: the size of Unity's instancing constant buffer.</summary>
        public const int MaxInstancesPerDraw = 1023;

        // tan(30 degrees): half the field of view of the camera the LOD distances are written for.
        const float ReferenceHalfFovTan = 0.57735027f;

        [SerializeField]
        [Tooltip("The plants to draw, as Tools/TerreinLab/Scatter plants wrote them.")]
        TerreinLabPlantData data;

        [SerializeField]
        [Min(1f)]
        [Tooltip("Chunks further than this many metres from the camera are not drawn (as a 60 degree camera sees them).")]
        float maxDrawDistance = 200f;

        [SerializeField]
        [Tooltip("The distance in metres at which each level of detail gives way to the next: the first entry ends LOD0.")]
        float[] lodDistances = { 20f, 40f, 70f, 120f };

        [SerializeField]
        [Tooltip("Let the most detailed level cast shadows. The other levels never do.")]
        bool castShadows = true;

        [SerializeField]
        [Tooltip("Let the plants receive shadows.")]
        bool receiveShadows = true;

        // What was built from the data, and what it was built from.
        [NonSerialized] TerreinLabPlantData builtFrom;
        [NonSerialized] int builtVersion;
        [NonSerialized] Matrix4x4 builtLocalToWorld;
        [NonSerialized] Matrix4x4[] worldMatrices;
        [NonSerialized] Bounds[] chunkWorldBounds;
        [NonSerialized] Bucket[] buckets;
        [NonSerialized] int lodSlots;
        [NonSerialized] bool warnedNoInstancing;
        [NonSerialized] bool warnedBadData;

        readonly Plane[] frustum = new Plane[6];

#if !UNITY_2022_1_OR_NEWER
        // Graphics.DrawMeshInstanced reads its matrices from the start of an array.
        readonly Matrix4x4[] batch = new Matrix4x4[MaxInstancesPerDraw];
#endif

        /// <summary>
        /// The plants of one variant at one level of detail, gathered from every chunk a camera
        /// sees, so they go to the GPU in as few calls as possible.
        /// </summary>
        sealed class Bucket
        {
            public Matrix4x4[] Matrices = new Matrix4x4[64];
            public int Count;
            public Bounds Bounds;

            public void Add(Matrix4x4[] source, int start, int length, Bounds chunkBounds)
            {
                if (Count + length > Matrices.Length)
                {
                    int size = Matrices.Length;
                    while (size < Count + length)
                        size *= 2;
                    Array.Resize(ref Matrices, size);
                }
                Array.Copy(source, start, Matrices, Count, length);
                if (Count == 0)
                    Bounds = chunkBounds;
                else
                    Bounds.Encapsulate(chunkBounds);
                Count += length;
            }
        }

        /// <summary>The plants to draw. Setting it rebuilds what is drawn at the next camera.</summary>
        public TerreinLabPlantData Data
        {
            get => data;
            set
            {
                data = value;
                builtFrom = null;
            }
        }

        /// <summary>Chunks further than this many metres from the camera are not drawn.</summary>
        public float MaxDrawDistance
        {
            get => maxDrawDistance;
            set => maxDrawDistance = Mathf.Max(1f, value);
        }

        /// <summary>Whether the most detailed level casts shadows.</summary>
        public bool CastShadows
        {
            get => castShadows;
            set => castShadows = value;
        }

        void OnEnable()
        {
            RenderPipelineManager.beginCameraRendering += OnBeginCameraRendering;
            Camera.onPreCull += OnPreCullCamera;
        }

        void OnDisable()
        {
            RenderPipelineManager.beginCameraRendering -= OnBeginCameraRendering;
            Camera.onPreCull -= OnPreCullCamera;
            // The matrices can be tens of megabytes; a disabled field does not need them.
            builtFrom = null;
            worldMatrices = null;
            chunkWorldBounds = null;
            buckets = null;
        }

        void OnValidate()
        {
            maxDrawDistance = Mathf.Max(1f, maxDrawDistance);
            if (lodDistances == null)
                lodDistances = new float[0];
            for (int i = 0; i < lodDistances.Length; i++)
                lodDistances[i] = Mathf.Max(0f, lodDistances[i]);
            builtFrom = null;
        }

        void OnDrawGizmosSelected()
        {
            if (data == null || !Build())
                return;
            Gizmos.color = new Color(0.4f, 0.8f, 0.3f, 0.5f);
            foreach (Bounds bounds in chunkWorldBounds)
                Gizmos.DrawWireCube(bounds.center, bounds.size);
        }

        void OnBeginCameraRendering(ScriptableRenderContext context, Camera camera)
        {
            Draw(camera);
        }

        void OnPreCullCamera(Camera camera)
        {
            // Only the built-in pipeline calls this, but should a scriptable pipeline ever call
            // both, the plants are drawn once.
            if (GraphicsSettings.currentRenderPipeline != null)
                return;
            Draw(camera);
        }

        bool ShouldDrawFor(Camera camera)
        {
            if (camera == null || data == null || !isActiveAndEnabled)
                return false;
            // Material and prefab previews, and reflection probes, have no use for grass.
            CameraType type = camera.cameraType;
            if (type == CameraType.Preview || type == CameraType.Reflection)
                return false;
            if ((camera.cullingMask & (1 << gameObject.layer)) == 0)
                return false;
            // A camera that renders one scene only, such as the Scene view in Prefab Mode.
            if (camera.scene.IsValid() && camera.scene != gameObject.scene)
                return false;
            return true;
        }

        /// <summary>
        /// Builds the world matrices and chunk bounds when the data or this object's transform has
        /// changed since they were last built.
        /// </summary>
        /// <returns>False when there is nothing to draw.</returns>
        bool Build()
        {
            Matrix4x4 localToWorld = transform.localToWorldMatrix;
            if (builtFrom == data && data != null && builtVersion == data.Version
                && builtLocalToWorld == localToWorld && worldMatrices != null)
                return true;

            builtFrom = null;
            if (data == null || data.InstanceCount == 0)
                return false;

            var variants = data.Variants;
            var chunks = data.Chunks;
            int count = data.InstanceCount;
            if (!IsConsistent(variants, chunks, count))
            {
                // SetContents checks this, but an asset edited by hand or merged badly is not
                // checked; better nothing drawn and one error than an exception every frame.
                if (!warnedBadData)
                {
                    warnedBadData = true;
                    Debug.LogError(
                        "TerreinLab: " + data.name + " points at plants or variants it does not hold; "
                        + "scatter the plants again.",
                        this);
                }
                return false;
            }
            if (worldMatrices == null || worldMatrices.Length != count)
                worldMatrices = new Matrix4x4[count];
            chunkWorldBounds = new Bounds[chunks.Count];

            lodSlots = 1;
            foreach (TerreinLabPlantData.Variant variant in variants)
            {
                if (variant != null)
                    lodSlots = Math.Max(lodSlots, variant.LodCount);
            }
            buckets = new Bucket[variants.Count * lodSlots];

            for (int c = 0; c < chunks.Count; c++)
            {
                TerreinLabPlantData.Chunk chunk = chunks[c];
                chunkWorldBounds[c] = TransformBounds(localToWorld, chunk.Bounds);
                int instance = chunk.FirstInstance;
                for (int run = 0; run < chunk.RunCount; run++)
                {
                    Matrix4x4 meshMatrix = variants[chunk.RunVariant(run)].MeshMatrix;
                    int end = instance + chunk.RunLength(run);
                    for (; instance < end; instance++)
                        worldMatrices[instance] = localToWorld * data.GetInstanceMatrix(instance) * meshMatrix;
                }
            }

            builtFrom = data;
            builtVersion = data.Version;
            builtLocalToWorld = localToWorld;
            return true;
        }

        void Draw(Camera camera)
        {
            if (!ShouldDrawFor(camera) || !SystemInfo.supportsInstancing || !Build())
                return;

            GeometryUtility.CalculateFrustumPlanes(camera, frustum);
            Vector3 eye = camera.transform.position;
            float lodBias = Mathf.Max(QualitySettings.lodBias, 0.01f);
            // Metres as a 60 degree camera sees them: a long lens brings the plants closer.
            float lensFactor = camera.orthographic
                ? 0f
                : Mathf.Tan(camera.fieldOfView * 0.5f * Mathf.Deg2Rad) / ReferenceHalfFovTan / lodBias;
            // An orthographic camera shows everything at one size, set by how much it takes in.
            float orthographicDistance = camera.orthographic
                ? camera.orthographicSize / ReferenceHalfFovTan / lodBias
                : 0f;

            foreach (Bucket bucket in buckets)
            {
                if (bucket != null)
                    bucket.Count = 0;
            }

            var variants = data.Variants;
            var chunks = data.Chunks;
            for (int c = 0; c < chunks.Count; c++)
            {
                Bounds bounds = chunkWorldBounds[c];
                float distance = camera.orthographic
                    ? orthographicDistance
                    : Mathf.Sqrt(bounds.SqrDistance(eye)) * lensFactor;
                if (distance > maxDrawDistance || !GeometryUtility.TestPlanesAABB(frustum, bounds))
                    continue;

                int level = 0;
                while (level < lodDistances.Length && distance > lodDistances[level])
                    level++;

                TerreinLabPlantData.Chunk chunk = chunks[c];
                int instance = chunk.FirstInstance;
                for (int run = 0; run < chunk.RunCount; run++)
                {
                    int variant = chunk.RunVariant(run);
                    int length = chunk.RunLength(run);
                    int lodCount = variants[variant].LodCount;
                    if (lodCount > 0 && length > 0)
                    {
                        int slot = variant * lodSlots + Math.Min(level, lodCount - 1);
                        Bucket bucket = buckets[slot] ?? (buckets[slot] = new Bucket());
                        bucket.Add(worldMatrices, instance, length, bounds);
                    }
                    instance += length;
                }
            }

            for (int slot = 0; slot < buckets.Length; slot++)
            {
                Bucket bucket = buckets[slot];
                if (bucket == null || bucket.Count == 0)
                    continue;
                TerreinLabPlantData.Variant variant = variants[slot / lodSlots];
                int lod = slot % lodSlots;
                Mesh mesh = variant.GetMesh(lod);
                Material material = variant.GetMaterial(lod);
                if (mesh == null || material == null)
                    continue;
                if (!material.enableInstancing)
                {
                    // Graphics would throw for every call, every frame; say it once instead.
                    if (!warnedNoInstancing)
                    {
                        warnedNoInstancing = true;
                        Debug.LogWarning(
                            "TerreinLab: material " + material.name + " of plant " + variant.Name
                            + " does not have Enable GPU Instancing on, so those plants are not drawn.",
                            this);
                    }
                    continue;
                }
                ShadowCastingMode shadows = castShadows && lod == 0 ? ShadowCastingMode.On : ShadowCastingMode.Off;
                DrawBucket(camera, bucket, mesh, material, shadows);
            }
        }

        void DrawBucket(Camera camera, Bucket bucket, Mesh mesh, Material material, ShadowCastingMode shadows)
        {
            int layer = gameObject.layer;
#if UNITY_2022_1_OR_NEWER
            var parameters = new RenderParams(material)
            {
                camera = camera,
                layer = layer,
                shadowCastingMode = shadows,
                receiveShadows = receiveShadows,
                // Instanced plants share one ambient probe; blending probes per plant is not
                // something instancing can do.
                lightProbeUsage = LightProbeUsage.Off,
                worldBounds = bucket.Bounds,
            };
            for (int submesh = 0; submesh < mesh.subMeshCount; submesh++)
            {
                for (int start = 0; start < bucket.Count; start += MaxInstancesPerDraw)
                {
                    int length = Math.Min(MaxInstancesPerDraw, bucket.Count - start);
                    Graphics.RenderMeshInstanced(parameters, mesh, submesh, bucket.Matrices, length, start);
                }
            }
#else
            for (int submesh = 0; submesh < mesh.subMeshCount; submesh++)
            {
                for (int start = 0; start < bucket.Count; start += MaxInstancesPerDraw)
                {
                    int length = Math.Min(MaxInstancesPerDraw, bucket.Count - start);
                    Array.Copy(bucket.Matrices, start, batch, 0, length);
                    Graphics.DrawMeshInstanced(
                        mesh, submesh, material, batch, length, null, shadows, receiveShadows, layer,
                        camera, LightProbeUsage.Off);
                }
            }
#endif
        }

        static bool IsConsistent(
            IReadOnlyList<TerreinLabPlantData.Variant> variants,
            IReadOnlyList<TerreinLabPlantData.Chunk> chunks,
            int count)
        {
            foreach (TerreinLabPlantData.Chunk chunk in chunks)
            {
                if (chunk == null || chunk.FirstInstance < 0)
                    return false;
                int end = chunk.FirstInstance;
                for (int run = 0; run < chunk.RunCount; run++)
                {
                    int variant = chunk.RunVariant(run);
                    if (variant < 0 || variant >= variants.Count || variants[variant] == null
                        || chunk.RunLength(run) < 0)
                        return false;
                    end += chunk.RunLength(run);
                }
                if (end > count)
                    return false;
            }
            return true;
        }

        /// <summary>The axis-aligned box that holds a box after a transform.</summary>
        static Bounds TransformBounds(Matrix4x4 matrix, Bounds bounds)
        {
            Vector3 centre = matrix.MultiplyPoint3x4(bounds.center);
            Vector3 e = bounds.extents;
            var extents = new Vector3(
                Mathf.Abs(matrix.m00) * e.x + Mathf.Abs(matrix.m01) * e.y + Mathf.Abs(matrix.m02) * e.z,
                Mathf.Abs(matrix.m10) * e.x + Mathf.Abs(matrix.m11) * e.y + Mathf.Abs(matrix.m12) * e.z,
                Mathf.Abs(matrix.m20) * e.x + Mathf.Abs(matrix.m21) * e.y + Mathf.Abs(matrix.m22) * e.z);
            return new Bounds(centre, extents * 2f);
        }
    }
}
