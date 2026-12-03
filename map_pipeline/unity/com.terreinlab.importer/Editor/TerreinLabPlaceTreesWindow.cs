using UnityEditor;
using UnityEngine;

namespace TerreinLab.Importing
{
    /// <summary>
    /// The <c>Tools/TerreinLab/Place trees</c> window: replaces the FBX's blob trees of the
    /// selected model with SpeedTrees from the project's library. See
    /// <see cref="TerreinLabTreePlacer"/> for how.
    /// </summary>
    internal sealed class TerreinLabPlaceTreesWindow : EditorWindow
    {
        /// <summary>Where the menu item sits.</summary>
        public const string MenuPath = "Tools/TerreinLab/Place trees";

        [SerializeField]
        TerreinLabTreePalette palette;

        [SerializeField]
        float radiusM;

        [SerializeField]
        bool skipDetected;

        [SerializeField]
        bool fitCrownWidth = true;

        [MenuItem(MenuPath)]
        static void Open()
        {
            var window = GetWindow<TerreinLabPlaceTreesWindow>(false, "Place trees", true);
            window.minSize = new Vector2(320f, 230f);
        }

        void OnEnable()
        {
            if (palette == null)
                palette = AssetDatabase.LoadAssetAtPath<TerreinLabTreePalette>(TerreinLabTreePlacer.DefaultPalettePath);
        }

        void OnSelectionChange()
        {
            Repaint();
        }

        void OnGUI()
        {
            TerreinLabModel model = TerreinLabModelSelection.Selected;
            EditorGUILayout.Space();
            if (model == null)
            {
                EditorGUILayout.HelpBox(
                    "Select a TerreinLab model, or anything in one, in the Hierarchy.", MessageType.Info);
            }
            else
            {
                EditorGUILayout.LabelField("Model", model.name, EditorStyles.boldLabel);
            }

            EditorGUILayout.Space();
            EditorGUILayout.BeginHorizontal();
            palette = (TerreinLabTreePalette)EditorGUILayout.ObjectField(
                new GUIContent("Palette", "Which species go where. Empty: the default palette, made on first use."),
                palette, typeof(TerreinLabTreePalette), false);
            if (GUILayout.Button(palette == null ? "Create" : "Edit", GUILayout.Width(50f)))
            {
                if (palette == null)
                    palette = TerreinLabTreePlacer.LoadOrCreateDefaultPalette();
                Selection.activeObject = palette;
                EditorGUIUtility.PingObject(palette);
            }
            EditorGUILayout.EndHorizontal();

            radiusM = Mathf.Max(0f, EditorGUILayout.FloatField(
                new GUIContent(
                    "Radius (m)",
                    "Only trees within this many metres of the Scene view pivot, to keep a shot quick to "
                    + "work with. 0 places every tree of the area."),
                radiusM));
            skipDetected = EditorGUILayout.Toggle(
                new GUIContent(
                    "Skip detected trees",
                    "Leave out the trees found in the height model but not in the BGT register."),
                skipDetected);
            fitCrownWidth = EditorGUILayout.Toggle(
                new GUIContent(
                    "Fit crown width",
                    "Stretch or squeeze each crown across, by up to a quarter, toward the measured crown."),
                fitCrownWidth);

            EditorGUILayout.Space();
            using (new EditorGUI.DisabledScope(model == null))
            {
                if (GUILayout.Button("Place trees", GUILayout.Height(28f)))
                    Run(model);
            }
            EditorGUILayout.HelpBox(
                "Replaces " + TerreinLabTreePlacer.ContainerName + " under the model and switches off "
                + TerreinLabNames.RegisteredTreesGroup + " and " + TerreinLabNames.DetectedTreesGroup
                + ". One undo step.",
                MessageType.None);
        }

        void Run(TerreinLabModel model)
        {
            var options = new TerreinLabTreePlacer.Options
            {
                Palette = palette,
                RadiusM = radiusM,
                SkipDetected = skipDetected,
                FitCrownWidth = fitCrownWidth,
            };
            if (TerreinLabTreePlacer.Place(model, options, out string message))
            {
                Debug.Log("TerreinLab: " + message, model);
                if (palette == null)
                    palette = AssetDatabase.LoadAssetAtPath<TerreinLabTreePalette>(TerreinLabTreePlacer.DefaultPalettePath);
            }
            else
            {
                Debug.LogWarning("TerreinLab: did not place trees: " + message, model);
                ShowNotification(new GUIContent(message));
            }
            // Leave OnGUI cleanly after a long operation and the dialogs it may have shown.
            GUIUtility.ExitGUI();
        }
    }
}
