using System.Collections.Generic;
using UnityEditor;
using UnityEngine;

namespace TerreinLab.Importing
{
    /// <summary>
    /// The <c>Tools/TerreinLab/Scatter plants</c> window: Megascans grass and groundcover over the
    /// lawns, verges and unpaved ground of the selected model. See
    /// <see cref="TerreinLabPlantScatter"/> for how.
    /// </summary>
    internal sealed class TerreinLabScatterPlantsWindow : EditorWindow
    {
        /// <summary>Where the menu item sits.</summary>
        public const string MenuPath = "Tools/TerreinLab/Scatter plants";

        [SerializeField]
        List<TerreinLabPlantPrototype> prototypes = new List<TerreinLabPlantPrototype>();

        [SerializeField]
        float greenPerSquareMetre = 2f;

        [SerializeField]
        float unpavedPerSquareMetre = 0.3f;

        [SerializeField]
        float radiusM = 150f;

        [SerializeField]
        int instanceCap = 300000;

        [SerializeField]
        int seed = 1;

        [SerializeField]
        float minScale = 0.8f;

        [SerializeField]
        float maxScale = 1.2f;

        [SerializeField]
        int maxVariants = 6;

        [SerializeField]
        Vector2 scroll;

        [MenuItem(MenuPath)]
        static void Open()
        {
            var window = GetWindow<TerreinLabScatterPlantsWindow>(false, "Scatter plants", true);
            window.minSize = new Vector2(420f, 420f);
        }

        void OnEnable()
        {
            if (prototypes == null)
                prototypes = new List<TerreinLabPlantPrototype>();
            if (prototypes.Count == 0)
                prototypes = TerreinLabPlantPrototype.FindInProject();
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
            EditorGUILayout.LabelField("Plants", EditorStyles.boldLabel);
            DrawPrototypes();

            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Density", EditorStyles.boldLabel);
            greenPerSquareMetre = Mathf.Max(0f, EditorGUILayout.FloatField(
                new GUIContent("Lawns and verges (/m²)", "Plants a square metre where landcover.png says green (class 2)."),
                greenPerSquareMetre));
            unpavedPerSquareMetre = Mathf.Max(0f, EditorGUILayout.FloatField(
                new GUIContent("Unpaved ground (/m²)", "Plants a square metre where landcover.png says unpaved (class 4)."),
                unpavedPerSquareMetre));

            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Area", EditorStyles.boldLabel);
            radiusM = Mathf.Max(0f, EditorGUILayout.FloatField(
                new GUIContent(
                    "Radius (m)",
                    "Only within this many metres of the Scene view pivot: a trailer shot is local, and "
                    + "grass far off is not seen. 0 scatters over the whole area, up to the cap."),
                radiusM));
            instanceCap = Mathf.Max(1, EditorGUILayout.IntField(
                new GUIContent("Plant cap", "The most plants in all. The density is thinned evenly to stay under it."),
                instanceCap));

            EditorGUILayout.Space();
            EditorGUILayout.LabelField("Variation", EditorStyles.boldLabel);
            seed = EditorGUILayout.IntField(
                new GUIContent("Seed", "Another seed gives another scatter; the same seed always the same one."), seed);
            EditorGUILayout.BeginHorizontal();
            EditorGUILayout.PrefixLabel(new GUIContent("Scale", "Each plant's uniform scale is chosen between these."));
            minScale = Mathf.Max(0.01f, EditorGUILayout.FloatField(minScale));
            maxScale = Mathf.Max(0.01f, EditorGUILayout.FloatField(maxScale));
            EditorGUILayout.EndHorizontal();
            maxVariants = Mathf.Clamp(EditorGUILayout.IntField(
                new GUIContent(
                    "Variants per plant",
                    "The most Megascans Var meshes to use of each plant. Each one is a draw call per level "
                    + "of detail, so more is slower to draw and hardly looks different."),
                maxVariants), 1, 64);

            EditorGUILayout.Space();
            using (new EditorGUI.DisabledScope(model == null))
            {
                if (GUILayout.Button("Scatter plants", GUILayout.Height(28f)))
                    Run(model);
            }
            EditorGUILayout.HelpBox(
                "Writes <scene>_<area>_Plants.asset next to the scene and draws it with a TerreinLab Plant "
                + "Field on " + TerreinLabPlantScatter.FieldObjectName + " under the model.",
                MessageType.None);
        }

        void DrawPrototypes()
        {
            scroll = EditorGUILayout.BeginScrollView(scroll, GUILayout.MinHeight(80f), GUILayout.MaxHeight(220f));
            float labelWidth = EditorGUIUtility.labelWidth;
            EditorGUIUtility.labelWidth = 52f;
            int remove = -1;
            for (int i = 0; i < prototypes.Count; i++)
            {
                TerreinLabPlantPrototype prototype = prototypes[i];
                EditorGUILayout.BeginHorizontal();
                prototype.enabled = EditorGUILayout.Toggle(prototype.enabled, GUILayout.Width(16f));
                var current = AssetDatabase.LoadAssetAtPath<DefaultAsset>(prototype.folder);
                var picked = (DefaultAsset)EditorGUILayout.ObjectField(
                    current, typeof(DefaultAsset), false, GUILayout.MinWidth(120f));
                if (picked != current)
                {
                    string path = picked != null ? AssetDatabase.GetAssetPath(picked) : string.Empty;
                    if (picked == null || AssetDatabase.IsValidFolder(path))
                        prototype.folder = path;
                }
                prototype.greenWeight = Mathf.Max(0f, EditorGUILayout.FloatField(
                    new GUIContent("Green", "How much of this plant on lawns and verges, relative to the others."),
                    prototype.greenWeight, GUILayout.Width(90f)));
                prototype.unpavedWeight = Mathf.Max(0f, EditorGUILayout.FloatField(
                    new GUIContent("Unpaved", "How much of this plant on unpaved ground, relative to the others."),
                    prototype.unpavedWeight, GUILayout.Width(90f)));
                if (GUILayout.Button("-", GUILayout.Width(20f)))
                    remove = i;
                EditorGUILayout.EndHorizontal();
            }
            EditorGUIUtility.labelWidth = labelWidth;
            if (remove >= 0)
                prototypes.RemoveAt(remove);
            if (prototypes.Count == 0)
                EditorGUILayout.HelpBox("No plants. Find them, or add a Megascans plant folder.", MessageType.None);
            EditorGUILayout.EndScrollView();

            EditorGUILayout.BeginHorizontal();
            if (GUILayout.Button(new GUIContent(
                    "Find Megascans plants",
                    "Replaces the list with every folder in Assets whose name starts with Wild Grass, Rough "
                    + "Meadow Grass, Nordic Coastal Groundcover, Red Fountain Grass or Basket Grass.")))
                prototypes = TerreinLabPlantPrototype.FindInProject();
            if (GUILayout.Button("Add folder"))
                prototypes.Add(new TerreinLabPlantPrototype());
            EditorGUILayout.EndHorizontal();
        }

        void Run(TerreinLabModel model)
        {
            var settings = new TerreinLabPlantScatter.Settings
            {
                Prototypes = prototypes,
                GreenPerSquareMetre = greenPerSquareMetre,
                UnpavedPerSquareMetre = unpavedPerSquareMetre,
                RadiusM = radiusM,
                InstanceCap = instanceCap,
                Seed = seed,
                MinScale = minScale,
                MaxScale = maxScale,
                MaxVariants = maxVariants,
            };
            if (TerreinLabPlantScatter.Scatter(model, settings, out string message))
            {
                Debug.Log("TerreinLab: " + message, model);
            }
            else
            {
                Debug.LogWarning("TerreinLab: did not scatter plants: " + message, model);
                ShowNotification(new GUIContent(message));
            }
            GUIUtility.ExitGUI();
        }
    }
}
