import { QuartzConfig } from "./quartz/cfg"
import * as Plugin from "./quartz/plugins"

/**
 * Quartz 4 Configuration
 *
 * See https://quartz.jzhao.xyz/configuration for more information.
 */
const config: QuartzConfig = {
  configuration: {
    pageTitle: "TensorGarden",
    pageTitleSuffix: "",
    enableSPA: true,
    enablePopovers: true,
    analytics: {
      provider: "plausible",
    },
    locale: "en-US",
    baseUrl: "zhangjunwei0233.github.io/TensorGarden",
    ignorePatterns: ["private", "templates", ".obsidian"],
    defaultDateType: "modified",
    theme: {
      fontOrigin: "local",
      cdnCaching: true,
      typography: {
        header: "LXGW WenKai TC",
        body: "LXGW WenKai TC",
        code: "LXGW WenKai Mono TC",
      },
      colors: {
        lightMode: {
          light: "#f9faf9",
          lightgray: "#e5e8e6",
          gray: "#8a928d",
          darkgray: "#3b403d",
          dark: "#1e2320",
          secondary: "#2f5d50",
          tertiary: "#5e8a78",
          highlight: "rgba(47, 93, 80, 0.09)",
          textHighlight: "rgba(94, 138, 120, 0.24)",
        },
        darkMode: {
          light: "#161617",
          lightgray: "#2c2c2e",
          gray: "#7a7a7e",
          darkgray: "#d4d4d6",
          dark: "#ededef",
          secondary: "#7cb39f",
          tertiary: "#9dc4b4",
          highlight: "rgba(124, 179, 159, 0.13)",
          textHighlight: "rgba(124, 179, 159, 0.26)",
        },
      },
    },
  },
  plugins: {
    transformers: [
      Plugin.FrontMatter(),
      Plugin.CreatedModifiedDate({
        priority: ["frontmatter", "git", "filesystem"],
      }),
      Plugin.SyntaxHighlighting({
        theme: {
          light: "github-light",
          dark: "github-dark",
        },
        keepBackground: false,
      }),
      Plugin.ObsidianFlavoredMarkdown({ enableInHtmlEmbed: false }),
      Plugin.GitHubFlavoredMarkdown(),
      Plugin.TableOfContents(),
      Plugin.CrawlLinks({ markdownLinkResolution: "shortest" }),
      Plugin.Description(),
      Plugin.Latex({ renderEngine: "katex" }),
    ],
    filters: [Plugin.RemoveDrafts()],
    emitters: [
      Plugin.AliasRedirects(),
      Plugin.ComponentResources(),
      Plugin.ContentPage(),
      Plugin.FolderPage(),
      Plugin.TagPage(),
      Plugin.ContentIndex({
        enableSiteMap: true,
        enableRSS: true,
      }),
      Plugin.Assets(),
      Plugin.Static(),
      Plugin.Favicon(),
      Plugin.NotFoundPage(),
      // Comment out CustomOgImages to speed up build time
      Plugin.CustomOgImages(),
    ],
  },
}

export default config
