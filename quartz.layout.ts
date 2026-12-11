import { PageLayout, SharedLayout } from "./quartz/cfg"
import * as Component from "./quartz/components"

// components shared across all pages
export const sharedPageComponents: SharedLayout = {
  head: Component.Head(),
  header: [],
  afterBody: [],
  footer: Component.Footer({
    author: {
      name: "Junwei Zhang",
      url: "https://zhangjunwei0233.github.io/",
    },
    links: {
      GitHub: "https://github.com/zhangjunwei0233/TensorGarden",
    },
  }),
}

// components for pages that display a single page (e.g. a single note)
export const defaultContentPageLayout: PageLayout = {
  beforeBody: [
    Component.ConditionalRender({
      component: Component.Breadcrumbs(),
      condition: (page) => page.fileData.slug !== "index" && page.fileData.slug !== "zh/index",
    }),
    Component.ArticleTitle(),
    Component.ConditionalRender({
      component: Component.ContentMeta(),
      condition: (page) => page.fileData.slug !== "index" && page.fileData.slug !== "zh/index",
    }),
    Component.TagList(),
    Component.ConditionalRender({
      component: Component.GardenTree(),
      condition: (page) => page.fileData.slug === "index" || page.fileData.slug === "zh/index",
    }),
  ],
  left: [
    Component.PageTitle(),
    Component.MobileOnly(Component.Spacer()),
    Component.Flex({
      components: [
        {
          Component: Component.Search(),
          grow: true,
        },
        { Component: Component.Darkmode() },
        { Component: Component.LanguageToggle() },
        { Component: Component.ReaderMode() },
      ],
    }),
    Component.Explorer(),
  ],
  right: [
    Component.Graph({
      localGraph: {
        fontSize: 0.3,
        opacityScale: 1.5,
        showTags: false,
      },
      globalGraph: {
        fontSize: 0.3,
        showTags: false,
      },
    }),
    Component.DesktopOnly(Component.TableOfContents()),
    // Component.Backlinks(),
  ],
}

// components for pages that display lists of pages  (e.g. tags or folders)
export const defaultListPageLayout: PageLayout = {
  beforeBody: [
    Component.ConditionalRender({
      component: Component.Breadcrumbs(),
      condition: (page) => page.fileData.slug !== "zh/index",
    }),
    Component.ArticleTitle(),
    Component.ConditionalRender({
      component: Component.ContentMeta(),
      condition: (page) => page.fileData.slug !== "zh/index",
    }),
    Component.ConditionalRender({
      component: Component.GardenTree(),
      condition: (page) => page.fileData.slug === "zh/index",
    }),
  ],
  left: [
    Component.PageTitle(),
    Component.MobileOnly(Component.Spacer()),
    Component.Flex({
      components: [
        {
          Component: Component.Search(),
          grow: true,
        },
        { Component: Component.Darkmode() },
        { Component: Component.LanguageToggle() },
        { Component: Component.ReaderMode() },
      ],
    }),
    Component.Explorer(),
  ],
  right: [
    Component.Graph({
      localGraph: {
        fontSize: 0.3,
        opacityScale: 1.5,
        showTags: false,
      },
      globalGraph: {
        fontSize: 0.3,
        showTags: false,
      },
    }),
    Component.DesktopOnly(Component.TableOfContents()),
  ],
}
