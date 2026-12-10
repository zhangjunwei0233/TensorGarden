import { QuartzTransformerPlugin } from "../types"
import rehypePrettyCode, { Options as CodeOptions, Theme as CodeTheme } from "rehype-pretty-code"
import { Element, Root as HtmlRoot } from "hast"
import { visit } from "unist-util-visit"

interface Theme extends Record<string, CodeTheme> {
  light: CodeTheme
  dark: CodeTheme
}

interface Options {
  theme?: Theme
  keepBackground?: boolean
}

const defaultOptions: Options = {
  theme: {
    light: "github-light",
    dark: "github-dark",
  },
  keepBackground: false,
}

function markDefaultOpenCodeBlocks() {
  return (tree: HtmlRoot) => {
    visit(tree, "element", (node) => {
      if (node.tagName !== "pre" || !Array.isArray(node.children) || node.children.length !== 1) {
        return
      }
      const code = node.children[0]
      if (code.type !== "element" || code.tagName !== "code") return
      const meta =
        (code.data as { meta?: string } | undefined)?.meta ??
        (typeof code.properties?.metastring === "string" ? code.properties.metastring : "")
      const strippedMeta = meta.replace(/"[^"]*"/g, "")
      if (/\bopen\b/.test(strippedMeta)) {
        node.data = { ...(node.data ?? {}), defaultOpen: true }
      }
    })
  }
}

function enhanceTitledCodeBlocks() {
  return (tree: HtmlRoot) => {
    visit(tree, "element", (node) => {
      if (
        node.tagName !== "figure" ||
        !node.properties ||
        !("data-rehype-pretty-code-figure" in node.properties)
      ) {
        return
      }

      const titleIdx = node.children.findIndex(
        (child): child is Element =>
          child.type === "element" &&
          child.tagName === "figcaption" &&
          Boolean(child.properties) &&
          "data-rehype-pretty-code-title" in (child.properties ?? {}),
      )
      const preIdx = node.children.findIndex(
        (child): child is Element => child.type === "element" && child.tagName === "pre",
      )
      if (titleIdx === -1 || preIdx === -1) return

      const titleEl = node.children[titleIdx] as Element
      const preEl = node.children[preIdx] as Element
      const defaultOpen = Boolean((node.data as { defaultOpen?: boolean } | undefined)?.defaultOpen)

      const existingClasses = Array.isArray(node.properties.className)
        ? node.properties.className.map(String)
        : typeof node.properties.className === "string"
          ? [node.properties.className]
          : []
      node.properties.className = [
        ...existingClasses,
        "code-collapsible",
        ...(defaultOpen ? [] : ["is-collapsed"]),
      ]

      const rawLang =
        (typeof titleEl.properties?.["data-language"] === "string"
          ? titleEl.properties["data-language"]
          : typeof preEl.properties?.["data-language"] === "string"
            ? preEl.properties["data-language"]
            : "") ?? ""
      const langLabel = rawLang && rawLang !== "plaintext" && rawLang !== "text" ? rawLang : ""

      titleEl.properties = {
        ...titleEl.properties,
        role: "button",
        tabIndex: 0,
        "aria-expanded": defaultOpen ? "true" : "false",
      }

      const rightChildren: Element[] = []
      if (langLabel) {
        rightChildren.push({
          type: "element",
          tagName: "span",
          properties: { className: ["code-header-lang"] },
          children: [{ type: "text", value: langLabel }],
        })
      }

      titleEl.children = [
        {
          type: "element",
          tagName: "span",
          properties: { className: ["code-header-left"] },
          children: [
            {
              type: "element",
              tagName: "span",
              properties: { className: ["code-fold-icon"], "aria-hidden": "true" },
              children: [],
            },
            {
              type: "element",
              tagName: "span",
              properties: { className: ["code-header-title"] },
              children: titleEl.children,
            },
          ],
        },
        {
          type: "element",
          tagName: "span",
          properties: { className: ["code-header-right"] },
          children: rightChildren,
        },
      ]

      const wrappedPre: Element = {
        type: "element",
        tagName: "div",
        properties: { className: ["code-collapsible-body"] },
        children: [
          {
            type: "element",
            tagName: "div",
            properties: { className: ["code-collapsible-inner"] },
            children: [preEl],
          },
        ],
      }

      node.children[preIdx] = wrappedPre
    })
  }
}

export const SyntaxHighlighting: QuartzTransformerPlugin<Partial<Options>> = (userOpts) => {
  const opts: CodeOptions = { ...defaultOptions, ...userOpts }

  return {
    name: "SyntaxHighlighting",
    htmlPlugins() {
      return [markDefaultOpenCodeBlocks, [rehypePrettyCode, opts], enhanceTitledCodeBlocks]
    },
  }
}
