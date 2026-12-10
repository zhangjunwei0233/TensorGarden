// @ts-ignore
import langToggleScript from "./scripts/languagetoggle.inline"
import styles from "./styles/languagetoggle.scss"
import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { FullSlug, resolveRelative } from "../util/path"
import { classNames } from "../util/lang"

function isZhSlug(slug?: string): boolean {
  if (!slug) return false
  return slug === "zh" || slug === "zh/index" || slug.startsWith("zh/")
}

const LanguageToggle: QuartzComponent = ({
  fileData,
  allFiles,
  displayClass,
}: QuartzComponentProps) => {
  const currentSlug = fileData.slug!
  const currentIsZh = isZhSlug(currentSlug) || fileData.frontmatter?.lang === "zh"
  const targetLang = currentIsZh ? "en" : "zh"

  // Find paired translation by shared frontmatter `translationKey`
  const key = fileData.frontmatter?.translationKey
  let targetSlug: FullSlug | undefined
  if (typeof key === "string" && key.length > 0) {
    const match = allFiles.find((f) => {
      if (f.frontmatter?.translationKey !== key) return false
      const fIsZh = isZhSlug(f.slug) || f.frontmatter?.lang === "zh"
      return fIsZh !== currentIsZh
    })
    if (match?.slug) {
      targetSlug = match.slug
    }
  }

  // Graceful fallback for pages that don't have a direct counterpart yet
  if (!targetSlug) {
    if (currentIsZh && currentSlug.startsWith("zh/NLP/")) {
      targetSlug = "NLP/index" as FullSlug
    } else {
      targetSlug = (currentIsZh ? "index" : "zh/index") as FullSlug
    }
  }

  const targetHref = resolveRelative(currentSlug, targetSlug)
  const tooltip = currentIsZh ? "Switch to English" : "切换到中文"

  return (
    <button
      type="button"
      class={classNames(displayClass, "lang-toggle")}
      data-target-href={targetHref}
      data-target-lang={targetLang}
      aria-label={tooltip}
      title={tooltip}
    >
      <svg
        xmlns="http://www.w3.org/2000/svg"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        stroke-width="2"
        stroke-linecap="round"
        stroke-linejoin="round"
        class="langIcon"
        aria-hidden="true"
      >
        <title>{tooltip}</title>
        <path d="m5 8 6 6" />
        <path d="m4 14 6-6 2-3" />
        <path d="M2 5h12" />
        <path d="M7 2h1" />
        <path d="m22 22-5-10-5 10" />
        <path d="M14 18h6" />
      </svg>
    </button>
  )
}

LanguageToggle.afterDOMLoaded = langToggleScript
LanguageToggle.css = styles

export default (() => LanguageToggle) satisfies QuartzComponentConstructor
