import { FullSlug, joinSegments, pathToRoot, resolveRelative } from "../util/path"
import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { classNames } from "../util/lang"
import { i18n } from "../i18n"

const PageTitle: QuartzComponent = ({ fileData, cfg, displayClass }: QuartzComponentProps) => {
  const title = cfg?.pageTitle ?? i18n(cfg.locale).propertyDefaults.title
  const slug = fileData.slug!
  const isZh = slug === "zh" || slug === "zh/index" || slug.startsWith("zh/")
  const baseDir = pathToRoot(slug)
  const homeHref = isZh ? resolveRelative(slug, "zh/index" as FullSlug) : baseDir
  const logoPath = joinSegments(baseDir, "static/logo.svg")
  return (
    <h2 class={classNames(displayClass, "page-title")}>
      <a href={homeHref}>
        <img class="page-title-logo" src={logoPath} alt="" width={28} height={28} />
        <span class="page-title-text">
          {title === "TensorGarden" ? (
            <>
              <span class="brand-tensor">Tensor</span>
              <span class="brand-garden">Garden</span>
            </>
          ) : (
            title
          )}
        </span>
      </a>
    </h2>
  )
}

PageTitle.css = `
.page-title {
  font-size: 1.75rem;
  margin: 0;
  font-family: var(--titleFont);
}

.page-title a {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
}

.page-title .brand-tensor {
  color: var(--brandTensor);
}

.page-title .brand-garden {
  color: var(--brandGarden);
  transition: color 0.18s ease;
}

.page-title a:hover .brand-garden {
  color: var(--tertiary);
}

.page-title-logo {
  width: 1.75rem;
  height: 1.75rem;
  flex-shrink: 0;
  margin: 0;
  transform: translateY(-1px);
}
`

export default (() => PageTitle) satisfies QuartzComponentConstructor
