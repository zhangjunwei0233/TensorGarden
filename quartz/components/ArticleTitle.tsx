import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { classNames } from "../util/lang"

const ArticleTitle: QuartzComponent = ({ fileData, displayClass }: QuartzComponentProps) => {
  const title = fileData.frontmatter?.title
  if (!title) {
    return null
  }
  const brand = "TensorGarden"
  const brandIdx = title.indexOf(brand)
  if (brandIdx !== -1) {
    const before = title.slice(0, brandIdx)
    const after = title.slice(brandIdx + brand.length)
    return (
      <h1 class={classNames(displayClass, "article-title")}>
        {before}
        <span class="brand-tensor">Tensor</span>
        <span class="brand-garden">Garden</span>
        {after}
      </h1>
    )
  }
  return <h1 class={classNames(displayClass, "article-title")}>{title}</h1>
}

ArticleTitle.css = `
.article-title {
  margin: 2rem 0 0 0;
}

.article-title .brand-tensor {
  color: var(--brandTensor);
}

.article-title .brand-garden {
  color: var(--brandGarden);
}
`

export default (() => ArticleTitle) satisfies QuartzComponentConstructor
