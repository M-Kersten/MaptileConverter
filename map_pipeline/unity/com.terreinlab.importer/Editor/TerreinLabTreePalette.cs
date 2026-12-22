using System;
using System.Collections.Generic;
using UnityEngine;

namespace TerreinLab.Importing
{
    /// <summary>
    /// Which SpeedTree species <c>Tools/TerreinLab/Place trees</c> puts where: an ordered list of
    /// rules on a tree's setting, height and crown shape, each with species to choose from.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The pipeline knows where a tree stands, how tall it is and how wide its crown is, but not
    /// what it is: the BGT register has no species, and the height model none either. A street
    /// tree, a park tree and a tree on a riverbank look different, though, and a ten-metre tree is
    /// not a forty-metre one, so the rules pick from what is known. The first rule that matches a
    /// tree wins; keep a rule that matches everything last, so no tree is left without one.
    /// </para>
    /// <para>
    /// Species are SpeedTree assets named by file name without <c>.st</c>, so the palette
    /// works in any project that holds the same library, wherever it was put. A name the project
    /// does not have is reported once and left out of the choice.
    /// </para>
    /// <para>
    /// Lives in the editor assembly because only the editor tool reads it: a player build never
    /// needs it.
    /// </para>
    /// </remarks>
    [CreateAssetMenu(menuName = "TerreinLab/Tree Palette", fileName = "TreePalette", order = 400)]
    public sealed class TerreinLabTreePalette : ScriptableObject
    {
        /// <summary>
        /// The setting a rule names to match every setting. The settings <c>trees.json</c> gives a
        /// tree are street, park, water, forest and yard (<c>tree_settings</c> in <c>src/trees.py</c>).
        /// </summary>
        public const string AnySetting = "any";

        /// <summary>One SpeedTree asset a rule can choose, and how often.</summary>
        [Serializable]
        public sealed class Species
        {
            [Tooltip("The SpeedTree file name without .st, such as Oak_White_Desktop_Field_1.")]
            public string name = string.Empty;

            [Min(0f)]
            [Tooltip("How often this species is chosen relative to the others in the rule.")]
            public float weight = 1f;

            /// <summary>An empty entry. Unity's serializer needs this.</summary>
            public Species()
            {
            }

            /// <summary>Creates an entry.</summary>
            /// <param name="name">The SpeedTree file name without <c>.st</c>.</param>
            /// <param name="weight">How often it is chosen relative to the others in its rule.</param>
            public Species(string name, float weight = 1f)
            {
                this.name = name;
                this.weight = weight;
            }
        }

        /// <summary>Which trees a list of species is for.</summary>
        [Serializable]
        public sealed class Rule
        {
            [Tooltip("What the rule is for, for people reading the palette.")]
            public string label = string.Empty;

            [Tooltip("The setting from trees.json -- street, park, water, forest or yard -- or \"any\".")]
            public string setting = AnySetting;

            [Min(0f)]
            [Tooltip("The rule matches trees at least this tall, in metres.")]
            public float minHeightM;

            [Min(0f)]
            [Tooltip("The rule matches trees shorter than this, in metres.")]
            public float maxHeightM = 1000f;

            [Min(0f)]
            [Tooltip("The rule matches trees whose crown is at least this wide for their height (crown diameter / height).")]
            public float minCrownRatio;

            [Min(0f)]
            [Tooltip("The rule matches trees whose crown is narrower than this for their height (crown diameter / height).")]
            public float maxCrownRatio = 100f;

            [Tooltip("The species to choose from, by weight.")]
            public List<Species> species = new List<Species>();

            /// <summary>An empty rule that matches everything. Unity's serializer needs this.</summary>
            public Rule()
            {
            }

            /// <summary>Creates a rule.</summary>
            /// <param name="label">What it is for.</param>
            /// <param name="setting">The setting it matches, or <see cref="AnySetting"/>.</param>
            /// <param name="species">SpeedTree names, all of weight 1.</param>
            public Rule(string label, string setting, params string[] species)
            {
                this.label = label;
                this.setting = setting;
                foreach (string name in species)
                    this.species.Add(new Species(name));
            }

            /// <summary>Whether the rule is for a tree.</summary>
            /// <param name="treeSetting">The tree's setting, such as <c>park</c>.</param>
            /// <param name="heightM">The tree's height in metres.</param>
            /// <param name="crownRatio">
            /// Crown diameter over height, or NaN when it is not known, in which case the crown
            /// limits are not applied.
            /// </param>
            public bool Matches(string treeSetting, float heightM, float crownRatio)
            {
                if (!string.IsNullOrEmpty(setting)
                    && !string.Equals(setting, AnySetting, StringComparison.OrdinalIgnoreCase)
                    && !string.Equals(setting, treeSetting, StringComparison.OrdinalIgnoreCase))
                    return false;
                if (heightM < minHeightM || heightM >= maxHeightM)
                    return false;
                if (!float.IsNaN(crownRatio) && (crownRatio < minCrownRatio || crownRatio >= maxCrownRatio))
                    return false;
                return true;
            }
        }

        [SerializeField]
        [Tooltip("The setting of a tree trees.json gives none, as from a pipeline older than settings.")]
        string fallbackSetting = "street";

        [SerializeField]
        [Min(1f)]
        [Tooltip("The height in metres assumed for a tree trees.json gives no height.")]
        float unknownHeightM = 10f;

        [SerializeField]
        [Tooltip("Tried in order; the first that matches a tree chooses its species. Keep a rule for every tree last.")]
        List<Rule> rules = DefaultRules();

        /// <summary>The setting of a tree that has none in <c>trees.json</c>.</summary>
        public string FallbackSetting => string.IsNullOrEmpty(fallbackSetting) ? "street" : fallbackSetting;

        /// <summary>The height in metres assumed for a tree with no height.</summary>
        public float UnknownHeightM => Mathf.Max(1f, unknownHeightM);

        /// <summary>The rules, in the order they are tried.</summary>
        public IReadOnlyList<Rule> Rules => rules;

        /// <summary>
        /// The palette a new asset gets: Dutch-looking species from the SpeedTree 8 desktop
        /// library, the street trees planes, maples, sweetgums, birch and oak, the parks oaks and
        /// beech, the waterside willow, alder and aspen.
        /// </summary>
        public static List<Rule> DefaultRules()
        {
            var narrow = new Rule(
                "Narrow crowns", AnySetting,
                "Aspen_Quaking_Desktop_1_Forest", "Maple_Sugar_Desktop_Forest_1_Narrow", "Spruce_Norway_Desktop_1_Field")
            {
                maxCrownRatio = 0.35f,
            };
            var young = new Rule(
                "Young street trees", "street",
                "Maple_Red_Sapling", "Sycamore_American_Sapling_1", "Birch_River_Sapling", "Dogwood_Desktop_Field")
            {
                maxHeightM = 8f,
            };
            string[] street =
            {
                "Sycamore_American_Desktop_Field", "Maple_Red_Desktop_Field", "Sweetgum_Desktop_1_Field",
                "Sweetgum_Desktop_2_Field", "Birch_River_Desktop_3_Residential", "Oak_White_Desktop_Field_1",
            };
            return new List<Rule>
            {
                // Before the narrow crowns: a young tree is slender anyway, and a sapling suits a
                // new street better than a spruce.
                young,
                narrow,
                new Rule("Street trees", "street", street),
                new Rule(
                    "Park trees", "park",
                    "Oak_White_Desktop_Field_1", "Oak_White_Desktop_Field_2", "Oak_White_Desktop_Field_3",
                    "Beech_Weeping_Desktop_1", "Maple_Sugar_Desktop_Field_2_Natural", "Sycamore_American_Desktop_Field",
                    "Alder_Desktop_Field"),
                new Rule(
                    "Waterside trees", "water",
                    "Willow_Peppermint_Desktop_Field", "Alder_Desktop_Field", "Aspen_Quaking_Desktop_3_Field",
                    "Aspen_Quaking_Desktop_4_Field"),
                new Rule(
                    "Woodland", "forest",
                    "Oak_White_Desktop_Forest", "Maple_Sugar_Desktop_Forest_2_Full", "Alder_Desktop_Forest",
                    "Birch_River_Desktop_2_Forest", "Spruce_Norway_Desktop_1_Forest", "Pine_Eastern_White_Desktop_Forest"),
                new Rule(
                    "Gardens", "yard",
                    "Apple_Desktop_Field", "Magnolia_Zenii_Desktop_Field", "Dogwood_Desktop_Field",
                    "Birch_River_Desktop_3_Residential", "Cedar_DwarfJapanese_Desktop_Field"),
                new Rule("Every other tree", AnySetting, street),
            };
        }

        /// <summary>Puts the default rules back.</summary>
        public void ResetToDefault()
        {
            fallbackSetting = "street";
            unknownHeightM = 10f;
            rules = DefaultRules();
        }

        // Called by Reset in the Inspector's context menu.
        void Reset()
        {
            ResetToDefault();
        }
    }
}
