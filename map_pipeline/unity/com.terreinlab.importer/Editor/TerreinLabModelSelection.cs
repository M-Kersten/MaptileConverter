using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace TerreinLab.Importing
{
    /// <summary>
    /// Finds the TerreinLab model a tool should work on, the folder its files came from, and the
    /// RD position the Scene view is looking at; and the small scene helpers the TerreinLab tools
    /// share.
    /// </summary>
    internal static class TerreinLabModelSelection
    {
        /// <summary>
        /// The <see cref="TerreinLabModel"/> on an object or on the nearest of its parents, so the
        /// model is found whether its root, a building or a tree is selected.
        /// </summary>
        /// <param name="start">Any object in the scene, or null.</param>
        /// <returns>The model, or null.</returns>
        public static TerreinLabModel FindModel(GameObject start)
        {
            // GetComponentInParent skips inactive objects, and a hidden tree group is inactive.
            for (Transform t = start != null ? start.transform : null; t != null; t = t.parent)
            {
                var model = t.GetComponent<TerreinLabModel>();
                if (model != null)
                    return model;
            }
            return null;
        }

        /// <summary>The model of the active selection, or null.</summary>
        public static TerreinLabModel Selected => FindModel(Selection.activeGameObject);

        /// <summary>
        /// The asset folder the model's <c>model.fbx</c> sits in, which also holds
        /// <c>trees.json</c> and <c>landcover.png</c>.
        /// </summary>
        /// <param name="model">A model in a scene.</param>
        /// <returns>An asset folder such as <c>Assets/Models/utrecht_dom</c>, or null.</returns>
        public static string FolderOf(TerreinLabModel model)
        {
            if (model == null)
                return null;

            // The original source, not the nearest prefab: a prefab or variant made from the model
            // lives elsewhere, and only the FBX has the files beside it.
            GameObject source = PrefabUtility.GetCorrespondingObjectFromOriginalSource(model.gameObject);
            string path = source != null ? AssetDatabase.GetAssetPath(source) : null;
            if (!string.IsNullOrEmpty(path) && TerreinLabFolder.IsModel(path, out _))
                return TerreinLabFolder.FolderOf(path);

            // An unpacked model has forgotten its FBX. The model in the project built for the same
            // area around the same origin is the one it came from.
            foreach (string guid in AssetDatabase.FindAssets("t:Model"))
            {
                path = AssetDatabase.GUIDToAssetPath(guid);
                if (TerreinLabFolder.IsModel(path, out TerreinLabMetadata metadata)
                    && metadata.Name == model.AreaName
                    && metadata.OriginRdX == model.OriginRdX
                    && metadata.OriginRdY == model.OriginRdY)
                    return TerreinLabFolder.FolderOf(path);
            }
            return null;
        }

        /// <summary>
        /// Reads a file beside the model, or explains in <paramref name="problem"/> why it cannot.
        /// </summary>
        /// <param name="model">A model in a scene.</param>
        /// <param name="fileName">The file name, such as <c>trees.json</c>.</param>
        /// <param name="assetPath">The file's asset path, or null.</param>
        /// <param name="problem">Why the file cannot be found, or null.</param>
        public static bool TryFindFile(TerreinLabModel model, string fileName, out string assetPath, out string problem)
        {
            assetPath = null;
            string folder = FolderOf(model);
            if (folder == null)
            {
                problem = "cannot find the model.fbx " + model.name + " came from, so not its "
                    + fileName + " either. Is the model an instance of a TerreinLab FBX in this project?";
                return false;
            }
            string path = TerreinLabFolder.Combine(folder, fileName);
            if (!File.Exists(path))
            {
                problem = "there is no " + fileName + " in " + folder + ". Copy it from the pipeline's "
                    + "output folder beside model.fbx.";
                return false;
            }
            assetPath = path;
            problem = null;
            return true;
        }

        /// <summary>
        /// The Scene view's pivot -- the point it orbits, the middle of what it frames -- in RD, or
        /// false when no Scene view is open.
        /// </summary>
        /// <param name="model">The model whose RD frame to use.</param>
        /// <param name="position">The pivot in RD and NAP.</param>
        public static bool TryGetSceneViewPivot(TerreinLabModel model, out RdNapPosition position)
        {
            SceneView view = SceneView.lastActiveSceneView;
            if (view == null || model == null)
            {
                position = default;
                return false;
            }
            position = model.WorldToRdNap(view.pivot);
            return true;
        }

        /// <summary>Every object under a root, the root included, with this exact name.</summary>
        /// <param name="root">Where to look.</param>
        /// <param name="name">The name. Case-sensitive, as in Blender.</param>
        public static List<GameObject> FindAllNamed(Transform root, string name)
        {
            var found = new List<GameObject>();
            foreach (Transform t in root.GetComponentsInChildren<Transform>(true))
            {
                if (t.name == name)
                    found.Add(t.gameObject);
            }
            return found;
        }

        /// <summary>A child directly under a parent with this exact name, or null.</summary>
        /// <param name="parent">The parent.</param>
        /// <param name="name">The name.</param>
        public static Transform FindChild(Transform parent, string name)
        {
            for (int i = 0; i < parent.childCount; i++)
            {
                Transform child = parent.GetChild(i);
                if (child.name == name)
                    return child;
            }
            return null;
        }

        /// <summary>The axis-aligned box that holds a box after a transform.</summary>
        /// <param name="matrix">The transform.</param>
        /// <param name="bounds">The box before it.</param>
        public static Bounds TransformBounds(Matrix4x4 matrix, Bounds bounds)
        {
            Vector3 centre = matrix.MultiplyPoint3x4(bounds.center);
            Vector3 e = bounds.extents;
            var extents = new Vector3(
                Mathf.Abs(matrix.m00) * e.x + Mathf.Abs(matrix.m01) * e.y + Mathf.Abs(matrix.m02) * e.z,
                Mathf.Abs(matrix.m10) * e.x + Mathf.Abs(matrix.m11) * e.y + Mathf.Abs(matrix.m12) * e.z,
                Mathf.Abs(matrix.m20) * e.x + Mathf.Abs(matrix.m21) * e.y + Mathf.Abs(matrix.m22) * e.z);
            return new Bounds(centre, extents * 2f);
        }

        /// <summary>A number for a log line: invariant culture, grouped thousands.</summary>
        /// <param name="value">The number.</param>
        public static string Count(int value)
        {
            return value.ToString("N0", CultureInfo.InvariantCulture);
        }
    }
}
