using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.AssetImporters;
using UnityEngine;
using UnityEngine.Rendering;

namespace TerreinLab.Importing
{
    /// <summary>
    /// One material as <c>materials.json</c> describes it: what the FBX could not carry.
    /// </summary>
    internal sealed class TerreinLabMaterialSpec
    {
        /// <summary>Colour map beside the FBX, or null.</summary>
        public string BaseMap;

        /// <summary>Normal map beside the FBX (OpenGL convention, as Unity's), or null.</summary>
        public string NormalMap;

        /// <summary>Metallic-smoothness map beside the FBX: metal in R, smoothness in A, or null.</summary>
        public string MaskMap;

        /// <summary>Multiplies <see cref="BaseMap"/>; the whole colour when there is none. sRGB.</summary>
        public Color BaseColor = Color.white;

        /// <summary>Metalness where there is no mask map.</summary>
        public float Metallic;

        /// <summary>Smoothness where there is no mask map.</summary>
        public float Smoothness = 0.5f;

        /// <summary>Whether transparent texels are cut away: fences, sign faces, road symbols.</summary>
        public bool AlphaClip;

        /// <summary>The alpha below which a texel is cut away.</summary>
        public float Cutoff = 0.5f;

        /// <summary>Whether both sides of a face are drawn.</summary>
        public bool DoubleSided;

        /// <summary>Emitted colour in sRGB times strength, or null for none.</summary>
        public Color? Emission;
    }

    /// <summary>
    /// Gives every material of a TerreinLab model what <c>materials.json</c> says it is: the
    /// metal and smoothness maps, the tint over a colour map, alpha clipping and two-sided faces
    /// that an FBX loses on the way.
    /// </summary>
    /// <remarks>
    /// <para>
    /// An FBX material carries a colour map, a normal map and a few scalars that importers read
    /// differently, so on its own the street furniture comes in as smooth plastic, a galvanised
    /// lamp post no different from a wooden bench, and a fence with an alpha channel is imported
    /// as Transparent, where it sorts badly against everything behind it. The pipeline writes the
    /// intended values beside the FBX (<c>write_material_list</c> in <c>blender/process.py</c>) and
    /// this applies them.
    /// </para>
    /// <para>
    /// Written for URP's Lit shader, which the material-description import already gives every
    /// material in a URP project. The property names it sets also exist on the built-in Standard
    /// shader where they mean the same, and each is set only where the shader has it, so a
    /// Built-in project gets the colours, maps and smoothness without the URP-only switches.
    /// </para>
    /// </remarks>
    internal static class TerreinLabMaterials
    {
        /// <summary>URP's Lit shader, which every material is moved to in a URP project.</summary>
        public const string UrpLitShader = "Universal Render Pipeline/Lit";

        struct Cached
        {
            public DateTime Stamp;
            public Dictionary<string, TerreinLabMaterialSpec> Specs;
        }

        // A model's materials are post-processed one after another during one import, each asking
        // for the same file; reading it once per change is enough.
        static readonly Dictionary<string, Cached> cache = new Dictionary<string, Cached>(StringComparer.Ordinal);

        /// <summary>Reads <c>materials.json</c> in a folder, or returns false when there is none.</summary>
        /// <param name="folder">An asset folder such as <c>Assets/area</c>.</param>
        /// <param name="specs">The materials by name, or null.</param>
        public static bool TryRead(string folder, out Dictionary<string, TerreinLabMaterialSpec> specs)
        {
            specs = null;
            string path = TerreinLabFolder.Combine(folder, TerreinLabNames.MaterialsFile);
            if (!File.Exists(path))
                return false;
            DateTime stamp = File.GetLastWriteTimeUtc(path);
            if (cache.TryGetValue(path, out Cached cached) && cached.Stamp == stamp)
            {
                specs = cached.Specs;
                return specs != null;
            }

            if (!MiniJson.TryParse(File.ReadAllText(path), out object root, out string error))
            {
                Debug.LogWarning(path + " is not JSON (" + error + "); materials keep what the FBX gave them.");
                cache[path] = new Cached { Stamp = stamp, Specs = null };
                return false;
            }

            specs = new Dictionary<string, TerreinLabMaterialSpec>(StringComparer.Ordinal);
            if (root is Dictionary<string, object> top
                && top.TryGetValue("materials", out object listed)
                && listed is Dictionary<string, object> materials)
            {
                foreach (var pair in materials)
                {
                    if (pair.Value is Dictionary<string, object> entry)
                        specs[pair.Key] = Parse(entry);
                }
            }
            cache[path] = new Cached { Stamp = stamp, Specs = specs };
            return true;
        }

        static TerreinLabMaterialSpec Parse(Dictionary<string, object> entry)
        {
            var spec = new TerreinLabMaterialSpec
            {
                BaseMap = Text(entry, "base_map"),
                NormalMap = Text(entry, "normal_map"),
                MaskMap = Text(entry, "mask_map"),
                Metallic = Number(entry, "metallic", 0f),
                Smoothness = Number(entry, "smoothness", 0.5f),
                AlphaClip = Flag(entry, "alpha_clip"),
                Cutoff = Number(entry, "cutoff", 0.5f),
                DoubleSided = Flag(entry, "double_sided"),
            };
            if (TryColour(entry, "base_color", out Color colour))
                spec.BaseColor = colour;
            if (TryColour(entry, "emission", out Color emission))
                spec.Emission = emission;
            return spec;
        }

        static string Text(Dictionary<string, object> entry, string key)
        {
            return entry.TryGetValue(key, out object value) && value is string text && text.Length > 0 ? text : null;
        }

        static float Number(Dictionary<string, object> entry, string key, float fallback)
        {
            return entry.TryGetValue(key, out object value) && value is double number && !double.IsNaN(number)
                ? (float)number
                : fallback;
        }

        static bool Flag(Dictionary<string, object> entry, string key)
        {
            return entry.TryGetValue(key, out object value) && value is bool flag && flag;
        }

        static bool TryColour(Dictionary<string, object> entry, string key, out Color colour)
        {
            colour = Color.white;
            if (!entry.TryGetValue(key, out object value) || !(value is List<object> list) || list.Count < 3)
                return false;
            float[] channels = new float[4] { 1f, 1f, 1f, 1f };
            for (int i = 0; i < Math.Min(4, list.Count); i++)
            {
                if (!(list[i] is double number))
                    return false;
                channels[i] = (float)number;
            }
            colour = new Color(channels[0], channels[1], channels[2], channels[3]);
            return true;
        }

        /// <summary>
        /// Applies <c>materials.json</c> to one material of a model being imported.
        /// </summary>
        /// <param name="material">The material, as the model import made it.</param>
        /// <param name="modelPath">The model's asset path.</param>
        /// <param name="context">
        /// The import context, to declare the textures and the list as dependencies, so they are
        /// imported first and a change to them reimports the model; null outside an import.
        /// </param>
        /// <returns>True when the list named the material and it was changed.</returns>
        public static bool Apply(Material material, string modelPath, AssetImportContext context)
        {
            if (material == null)
                return false;
            string folder = TerreinLabFolder.FolderOf(modelPath);
            string list = TerreinLabFolder.Combine(folder, TerreinLabNames.MaterialsFile);
            // A list that arrives after the model is caught by the postprocessor's marker files
            // (OnPostprocessAllAssets); one that changes afterwards, by this.
            if (context != null && File.Exists(list))
                context.DependsOnSourceAsset(list);
            if (!TryRead(folder, out var specs) || !specs.TryGetValue(material.name, out TerreinLabMaterialSpec spec))
                return false;
            Apply(material, spec, folder, context);
            return true;
        }

        /// <summary>Sets a material up as <paramref name="spec"/> describes.</summary>
        /// <param name="material">The material.</param>
        /// <param name="spec">What it should be.</param>
        /// <param name="folder">The folder its textures lie in.</param>
        /// <param name="context">The import context, or null.</param>
        public static void Apply(Material material, TerreinLabMaterialSpec spec, string folder, AssetImportContext context)
        {
            // In a URP project the description import already made a Lit material; one made
            // otherwise (an extracted material from before URP was installed) is moved to it.
            if (GraphicsSettings.currentRenderPipeline != null)
            {
                Shader lit = Shader.Find(UrpLitShader);
                if (lit != null && material.shader != lit)
                    material.shader = lit;
            }

            Texture2D baseMap = Load(folder, spec.BaseMap, context);
            Texture2D normalMap = Load(folder, spec.NormalMap, context);
            Texture2D maskMap = Load(folder, spec.MaskMap, context);

            if (baseMap != null)
            {
                SetTexture(material, "_BaseMap", baseMap);
                SetTexture(material, "_MainTex", baseMap);
            }
            // Material colours are given in sRGB, as the Inspector shows them; Unity converts
            // them for a Linear project itself.
            SetColour(material, "_BaseColor", spec.BaseColor);
            SetColour(material, "_Color", spec.BaseColor);

            if (normalMap != null)
            {
                SetTexture(material, "_BumpMap", normalMap);
                SetFloat(material, "_BumpScale", 1f);
                material.EnableKeyword("_NORMALMAP");
            }

            if (maskMap != null)
            {
                SetTexture(material, "_MetallicGlossMap", maskMap);
                material.EnableKeyword("_METALLICSPECGLOSSMAP");
                // With a map, URP reads metal from its R and scales its A by _Smoothness, so the
                // map decides and the scale stays at one.
                SetFloat(material, "_Smoothness", 1f);
                SetFloat(material, "_GlossMapScale", 1f);
                // Smoothness from the metallic map's alpha, not from the albedo's.
                SetFloat(material, "_SmoothnessTextureChannel", 0f);
                material.DisableKeyword("_SMOOTHNESS_TEXTURE_ALBEDO_CHANNEL_A");
            }
            else
            {
                SetTexture(material, "_MetallicGlossMap", null);
                material.DisableKeyword("_METALLICSPECGLOSSMAP");
                SetFloat(material, "_Metallic", spec.Metallic);
                SetFloat(material, "_Smoothness", spec.Smoothness);
                SetFloat(material, "_Glossiness", spec.Smoothness);
            }
            // The importer's guess at specular from the FBX's shininess is not ours to keep.
            SetFloat(material, "_WorkflowMode", 1f);
            material.DisableKeyword("_SPECULAR_SETUP");

            ApplySurface(material, spec);

            if (spec.Emission.HasValue)
            {
                SetColour(material, "_EmissionColor", spec.Emission.Value);
                material.EnableKeyword("_EMISSION");
                material.globalIlluminationFlags = MaterialGlobalIlluminationFlags.RealtimeEmissive;
            }
        }

        /// <summary>
        /// Opaque or alpha-clipped, one- or two-sided: never Transparent, which an FBX with an
        /// alpha channel imports as and which sorts a fence against the street behind it.
        /// </summary>
        static void ApplySurface(Material material, TerreinLabMaterialSpec spec)
        {
            SetFloat(material, "_Surface", 0f);
            SetFloat(material, "_Blend", 0f);
            SetFloat(material, "_ZWrite", 1f);
            SetFloat(material, "_SrcBlend", (float)BlendMode.One);
            SetFloat(material, "_DstBlend", (float)BlendMode.Zero);
            material.DisableKeyword("_SURFACE_TYPE_TRANSPARENT");
            material.DisableKeyword("_ALPHAPREMULTIPLY_ON");
            material.DisableKeyword("_ALPHABLEND_ON");

            if (spec.AlphaClip)
            {
                SetFloat(material, "_AlphaClip", 1f);
                SetFloat(material, "_Cutoff", spec.Cutoff);
                // The built-in Standard shader's own switch: 1 is Cutout.
                SetFloat(material, "_Mode", 1f);
                material.EnableKeyword("_ALPHATEST_ON");
                material.SetOverrideTag("RenderType", "TransparentCutout");
                material.renderQueue = (int)RenderQueue.AlphaTest;
            }
            else
            {
                SetFloat(material, "_AlphaClip", 0f);
                SetFloat(material, "_Mode", 0f);
                material.DisableKeyword("_ALPHATEST_ON");
                material.SetOverrideTag("RenderType", "Opaque");
                material.renderQueue = (int)RenderQueue.Geometry;
            }

            SetFloat(material, "_Cull", (float)(spec.DoubleSided ? CullMode.Off : CullMode.Back));
            material.doubleSidedGI = spec.DoubleSided;
        }

        static Texture2D Load(string folder, string file, AssetImportContext context)
        {
            if (string.IsNullOrEmpty(file))
                return null;
            string path = TerreinLabFolder.Combine(folder, file);
            if (!File.Exists(path))
                return null;
            // Declared before loading: the texture is then imported before the model reads it,
            // and the model is reimported when it changes.
            if (context != null)
                context.DependsOnArtifact(path);
            return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
        }

        static void SetTexture(Material material, string property, Texture texture)
        {
            if (material.HasProperty(property))
                material.SetTexture(property, texture);
        }

        static void SetColour(Material material, string property, Color colour)
        {
            if (material.HasProperty(property))
                material.SetColor(property, colour);
        }

        static void SetFloat(Material material, string property, float value)
        {
            if (material.HasProperty(property))
                material.SetFloat(property, value);
        }
    }
}
