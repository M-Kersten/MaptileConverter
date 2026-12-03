using System;
using System.Collections.Generic;
using UnityEngine;
using Object = UnityEngine.Object;

namespace TerreinLab.Importing
{
    /// <summary>
    /// The ground of a TerreinLab model as something to drop plants onto: temporary Mesh
    /// Colliders on the ground objects only, and a ray straight down that hits nothing else.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A tuft of grass belongs on the lawn, not on the roof above it or the canopy of a tree, so
    /// only the objects <c>blender/process.py</c> builds as ground are hit:
    /// </para>
    /// <list type="bullet">
    /// <item><description>
    /// Layered style (<c>build_layered</c>): every piece of the ground sheet carries
    /// <c>maptile_ground</c> and a <c>maptile_role</c> of terrain, road, walkway or grass, which the
    /// importer keeps on a <see cref="TerreinLabProperties"/>. They sit under
    /// <c>&lt;prefix&gt;_Terrain</c> and <c>Terrain_Cutout</c>.
    /// </description></item>
    /// <item><description>
    /// Classic style (<c>build_terrain</c>, <c>build_roads</c>): one object called <c>Terrain</c>
    /// with no properties, and the roads under <c>Roads</c> just above it.
    /// </description></item>
    /// </list>
    /// <para>
    /// The colliders are added for the duration of a scatter and removed by <see cref="Dispose"/>;
    /// they are marked not to be saved, so even a crash in between leaves the scene file clean.
    /// An object that already has a Mesh Collider of its own mesh keeps it and is used as is.
    /// </para>
    /// </remarks>
    internal sealed class TerreinLabGround : IDisposable
    {
        /// <summary>The terrain object of the classic style (<c>build_terrain</c> in <c>blender/process.py</c>).</summary>
        public const string ClassicTerrainName = "Terrain";

        /// <summary>The parent of the classic style's roads (<c>_Layer("Roads", "Roads")</c>).</summary>
        public const string ClassicRoadsParent = "Roads";

        /// <summary>The parent of the layered style's grass (<c>_Layer("Terrain Cutout", "Terrain_Cutout")</c>).</summary>
        public const string CutoutParent = "Terrain_Cutout";

        /// <summary>The end of the layered style's terrain parent, <c>&lt;prefix&gt;_Terrain</c>.</summary>
        public const string LayeredTerrainSuffix = "_Terrain";

        /// <summary>The parent of the physics proxies, which are never ground to plant on.</summary>
        public const string CollisionParent = "Collision";

        /// <summary>The <c>maptile_role</c> values of the pieces of ground (<c>LAYER_ROLES</c> in <c>blender/process.py</c>).</summary>
        static readonly HashSet<string> GroundRoles = new HashSet<string>(StringComparer.Ordinal)
        {
            "terrain", "road", "walkway", "grass",
        };

        readonly List<MeshCollider> added = new List<MeshCollider>();
        readonly HashSet<Collider> ground = new HashSet<Collider>();
        readonly RaycastHit[] hits = new RaycastHit[64];
        float top = float.NegativeInfinity;
        float bottom = float.PositiveInfinity;

        TerreinLabGround()
        {
        }

        /// <summary>How many ground objects can be hit.</summary>
        public int ObjectCount => ground.Count;

        /// <summary>
        /// Whether an object is part of the ground, by the properties and names
        /// <c>blender/process.py</c> gives it.
        /// </summary>
        /// <param name="target">An object of the model.</param>
        /// <param name="root">The model root, where the search for a ground parent stops.</param>
        public static bool IsGround(Transform target, Transform root)
        {
            var properties = target.GetComponent<TerreinLabProperties>();
            if (properties != null)
            {
                if (properties.IsGround)
                    return true;
                string role = properties.MaptileRole;
                if (role != null && GroundRoles.Contains(role))
                    return true;
            }
            // Blender would call a second one "Terrain.001".
            if (target.name == ClassicTerrainName || target.name.StartsWith(ClassicTerrainName + ".", StringComparison.Ordinal))
                return true;
            for (Transform parent = target.parent; parent != null && parent != root; parent = parent.parent)
            {
                string name = parent.name;
                if (name == CollisionParent)
                    return false;
                if (name == ClassicRoadsParent || name == CutoutParent
                    || name.EndsWith(LayeredTerrainSuffix, StringComparison.Ordinal))
                    return true;
            }
            return false;
        }

        /// <summary>
        /// Gets the ground of a model ready to be hit: a Mesh Collider on every active ground
        /// object whose bounds reach into <paramref name="area"/>.
        /// </summary>
        /// <param name="model">The model.</param>
        /// <param name="area">The part of the world to plant in; only X and Z are compared. Null for all of it.</param>
        public static TerreinLabGround Prepare(TerreinLabModel model, Bounds? area)
        {
            var result = new TerreinLabGround();
            Transform root = model.transform;
            try
            {
                foreach (MeshFilter filter in root.GetComponentsInChildren<MeshFilter>(false))
                {
                    Mesh mesh = filter.sharedMesh;
                    if (mesh == null || !IsGround(filter.transform, root))
                        continue;
                    var renderer = filter.GetComponent<Renderer>();
                    Bounds bounds = renderer != null
                        ? renderer.bounds
                        : TerreinLabModelSelection.TransformBounds(filter.transform.localToWorldMatrix, mesh.bounds);
                    if (area.HasValue && !OverlapsAcross(bounds, area.Value))
                        continue;

                    MeshCollider collider = null;
                    foreach (MeshCollider own in filter.GetComponents<MeshCollider>())
                    {
                        if (own.enabled && own.sharedMesh == mesh && !own.isTrigger)
                            collider = own;
                    }
                    if (collider == null)
                    {
                        collider = filter.gameObject.AddComponent<MeshCollider>();
                        // Never written into the scene, whatever happens before Dispose.
                        collider.hideFlags = HideFlags.HideAndDontSave;
                        if (collider.sharedMesh != mesh)
                            collider.sharedMesh = mesh;
                        result.added.Add(collider);
                    }
                    result.ground.Add(collider);
                    result.top = Mathf.Max(result.top, bounds.max.y);
                    result.bottom = Mathf.Min(result.bottom, bounds.min.y);
                }
            }
            catch
            {
                result.Dispose();
                throw;
            }
            // Edit mode does not simulate, so the new colliders reach the physics scene only now.
            Physics.SyncTransforms();
            return result;
        }

        /// <summary>
        /// The highest point of the ground straight below a position, whatever else is above it.
        /// </summary>
        /// <param name="world">A world position; only X and Z are used.</param>
        /// <param name="point">The point on the ground.</param>
        /// <returns>False when there is no ground there.</returns>
        public bool TryGetGround(Vector3 world, out Vector3 point)
        {
            point = default;
            if (ground.Count == 0)
                return false;
            var origin = new Vector3(world.x, top + 1f, world.z);
            int count = Physics.RaycastNonAlloc(
                origin, Vector3.down, hits, top - bottom + 2f, ~0, QueryTriggerInteraction.Ignore);
            bool found = false;
            for (int i = 0; i < count; i++)
            {
                if (!ground.Contains(hits[i].collider))
                    continue;
                // The hits come in no particular order; a kerb above the road below it wins.
                if (!found || hits[i].point.y > point.y)
                    point = hits[i].point;
                found = true;
            }
            return found;
        }

        /// <summary>Removes the colliders this added.</summary>
        public void Dispose()
        {
            foreach (MeshCollider collider in added)
            {
                if (collider != null)
                    Object.DestroyImmediate(collider);
            }
            added.Clear();
            ground.Clear();
        }

        static bool OverlapsAcross(Bounds a, Bounds b)
        {
            return a.min.x <= b.max.x && a.max.x >= b.min.x && a.min.z <= b.max.z && a.max.z >= b.min.z;
        }
    }
}
