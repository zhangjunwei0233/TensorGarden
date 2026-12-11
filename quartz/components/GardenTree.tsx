// @ts-ignore
import gardenTreeScript from "./scripts/gardentree.inline"
import styles from "./styles/gardentree.scss"
import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { FullSlug, resolveRelative } from "../util/path"
import { classNames } from "../util/lang"

type NodeStatus = "planted" | "sprout" | "seed" | "bloom"
type NodeZone = "root" | "trunk" | "bough" | "crown"

interface TopicNodeConfig {
  id: string
  x: number
  y: number
  zone: NodeZone
  status: NodeStatus
  label: { zh: string; en: string }
  desc: { zh: string; en: string }
  labelAlign: "start" | "middle" | "end"
  dx?: number
  dy: number
  targetSlug?: { zh?: FullSlug; en?: FullSlug }
  countPrefix?: { zh?: string; en?: string }
}

interface DependencyEdge {
  u: string
  v: string
  d: string
  kind: "primary" | "cross"
}

const TOPIC_NODES: TopicNodeConfig[] = [
  {
    id: "linalg",
    x: 202,
    y: 434,
    zone: "root",
    status: "seed",
    label: { zh: "线性代数", en: "Linear Algebra" },
    desc: {
      zh: "向量空间、矩阵变换与特征分解，承载表示与几何直觉",
      en: "Vector spaces, matrix transformations, and eigendecompositions",
    },
    labelAlign: "middle",
    dy: 26,
  },
  {
    id: "prob",
    x: 418,
    y: 448,
    zone: "root",
    status: "sprout",
    label: { zh: "概率论与数理统计", en: "Probability & Statistics" },
    desc: {
      zh: "分布、最大似然与贝叶斯推断，量化不确定性的语言",
      en: "Distributions, maximum likelihood, and Bayesian inference",
    },
    labelAlign: "middle",
    dy: 27,
    targetSlug: { zh: "zh/概率论与数理统计/index" as FullSlug },
    countPrefix: { zh: "zh/概率论与数理统计/" },
  },
  {
    id: "opt",
    x: 632,
    y: 430,
    zone: "root",
    status: "seed",
    label: { zh: "微积分与最优化", en: "Calculus & Optimization" },
    desc: {
      zh: "梯度、链式法则与凸优化，驱动模型从误差中学习的引擎",
      en: "Gradients, chain rule, and convex optimization driving learning",
    },
    labelAlign: "middle",
    dy: 26,
  },
  {
    id: "ml",
    x: 426,
    y: 294,
    zone: "trunk",
    status: "planted",
    label: { zh: "机器学习", en: "Machine Learning" },
    desc: {
      zh: "监督与无监督学习的核心范式、经典模型与泛化直觉",
      en: "Core paradigms and classical models across supervised & unsupervised learning",
    },
    labelAlign: "start",
    dx: 24,
    dy: 4,
    targetSlug: {
      zh: "zh/机器学习/index" as FullSlug,
      en: "Machine-Learning/index" as FullSlug,
    },
    countPrefix: {
      zh: "zh/机器学习/",
      en: "Machine-Learning/",
    },
  },
  {
    id: "cv",
    x: 192,
    y: 188,
    zone: "bough",
    status: "seed",
    label: { zh: "计算机视觉 (CV)", en: "Computer Vision" },
    desc: {
      zh: "卷积表征、视觉注意力与生成模型，让机器理解图像世界",
      en: "Convolutional representations, vision transformers, and visual generation",
    },
    labelAlign: "middle",
    dy: -24,
  },
  {
    id: "nlp",
    x: 408,
    y: 162,
    zone: "bough",
    status: "planted",
    label: { zh: "自然语言处理 (NLP)", en: "NLP" },
    desc: {
      zh: "分词、词向量、语言模型与 Transformer 序列架构",
      en: "Natural language processing: tokenization, language modeling, and neural sequence architectures",
    },
    labelAlign: "start",
    dx: 22,
    dy: 4,
    targetSlug: {
      zh: "zh/NLP/index" as FullSlug,
      en: "NLP/index" as FullSlug,
    },
    countPrefix: {
      zh: "zh/NLP/",
      en: "NLP/",
    },
  },
  {
    id: "rl",
    x: 648,
    y: 174,
    zone: "bough",
    status: "seed",
    label: { zh: "强化学习 (RL)", en: "Reinforcement Learning" },
    desc: {
      zh: "马尔可夫决策、策略梯度与价值迭代，在交互中优化长期回报",
      en: "MDPs, policy gradients, and sequential decision-making under feedback",
    },
    labelAlign: "middle",
    dy: -24,
  },
  {
    id: "llm",
    x: 424,
    y: 82,
    zone: "crown",
    status: "bloom",
    label: { zh: "大语言模型 (LLM)", en: "Large Language Models" },
    desc: {
      zh: "预训练、Scaling Laws、后训练对齐与高效推理系统（萌芽中）",
      en: "Pretraining, scaling laws, post-training alignment, and inference systems",
    },
    labelAlign: "middle",
    dy: -28,
  },
]

// Dependency curves following the organic asymmetric anatomy of the tree
const DEPENDENCY_EDGES: DependencyEdge[] = [
  // Primary anatomical flow (roots -> trunk -> boughs -> crown)
  { u: "linalg", v: "ml", d: "M 202 434 C 284 416, 368 394, 408 362 C 418 340, 424 318, 426 294", kind: "primary" },
  { u: "prob", v: "ml", d: "M 418 448 C 414 408, 420 356, 426 294", kind: "primary" },
  { u: "opt", v: "ml", d: "M 632 430 C 548 410, 466 392, 434 360 C 428 338, 427 316, 426 294", kind: "primary" },

  { u: "ml", v: "cv", d: "M 426 294 C 422 258, 396 244, 338 228 C 282 214, 232 204, 192 188", kind: "primary" },
  { u: "ml", v: "nlp", d: "M 426 294 C 424 248, 412 206, 408 162", kind: "primary" },
  { u: "ml", v: "rl", d: "M 426 294 C 430 250, 456 232, 514 214 C 566 198, 610 188, 648 174", kind: "primary" },

  { u: "nlp", v: "llm", d: "M 408 162 C 406 130, 414 106, 424 82", kind: "primary" },
  { u: "rl", v: "llm", d: "M 648 174 C 594 126, 512 96, 424 82", kind: "cross" },
  { u: "cv", v: "llm", d: "M 192 188 C 248 130, 334 96, 424 82", kind: "cross" },
]

// Lush organically clustered botanical leaves echoing logo.svg silhouette
interface LeafSpec {
  x: number
  y: number
  angle: number
  scale: number
  tone: "dark" | "mid" | "light" | "amber"
}

const BOTANICAL_LEAVES: LeafSpec[] = [
  // Outer-left foliage cluster (around left bough tips, clear of CV label at 192,164)
  { x: 108, y: 190, angle: -172, scale: 1.05, tone: "mid" },
  { x: 118, y: 176, angle: -146, scale: 0.92, tone: "dark" },
  { x: 102, y: 208, angle: 162, scale: 0.96, tone: "light" },
  { x: 126, y: 218, angle: 140, scale: 0.86, tone: "mid" },
  { x: 138, y: 142, angle: -136, scale: 1.08, tone: "dark" },
  { x: 152, y: 132, angle: -116, scale: 0.88, tone: "light" },
  { x: 124, y: 156, angle: -160, scale: 0.84, tone: "light" },
  { x: 164, y: 222, angle: 126, scale: 0.9, tone: "dark" },
  { x: 186, y: 230, angle: 108, scale: 0.82, tone: "light" },

  // Inner-left & upper-left bridge foliage
  { x: 256, y: 132, angle: -82, scale: 1.05, tone: "dark" },
  { x: 244, y: 120, angle: -110, scale: 0.92, tone: "mid" },
  { x: 272, y: 138, angle: -54, scale: 0.9, tone: "light" },
  { x: 252, y: 146, angle: -138, scale: 0.78, tone: "light" },
  { x: 274, y: 220, angle: 132, scale: 0.88, tone: "mid" },
  { x: 292, y: 226, angle: 108, scale: 0.78, tone: "light" },
  { x: 318, y: 104, angle: -124, scale: 1.04, tone: "mid" },
  { x: 304, y: 116, angle: -148, scale: 0.88, tone: "dark" },
  { x: 334, y: 98, angle: -98, scale: 0.85, tone: "light" },
  { x: 344, y: 150, angle: -162, scale: 0.84, tone: "dark" },
  { x: 356, y: 196, angle: -154, scale: 0.8, tone: "mid" },

  // Crown apex lush cluster (framing LLM at 424,82 with open sky above 424,54)
  { x: 356, y: 78, angle: -148, scale: 1.02, tone: "dark" },
  { x: 346, y: 92, angle: -166, scale: 0.88, tone: "light" },
  { x: 372, y: 68, angle: -126, scale: 0.94, tone: "mid" },
  { x: 382, y: 84, angle: -158, scale: 0.82, tone: "amber" },
  { x: 472, y: 70, angle: -52, scale: 0.98, tone: "dark" },
  { x: 488, y: 82, angle: -28, scale: 0.9, tone: "mid" },
  { x: 500, y: 98, angle: -12, scale: 0.84, tone: "light" },
  { x: 462, y: 86, angle: -24, scale: 0.82, tone: "amber" },
  { x: 396, y: 118, angle: -142, scale: 0.82, tone: "mid" },
  { x: 444, y: 114, angle: -36, scale: 0.85, tone: "amber" },
  { x: 492, y: 118, angle: -42, scale: 0.95, tone: "dark" },
  { x: 514, y: 112, angle: -66, scale: 0.88, tone: "light" },
  { x: 534, y: 122, angle: -34, scale: 0.92, tone: "mid" },

  // Inner-right & outer-right lush foliage cluster (clear of RL label at 648,150)
  { x: 562, y: 132, angle: -116, scale: 1.02, tone: "dark" },
  { x: 576, y: 120, angle: -88, scale: 0.9, tone: "mid" },
  { x: 550, y: 146, angle: -140, scale: 0.82, tone: "light" },
  { x: 574, y: 204, angle: 56, scale: 0.88, tone: "mid" },
  { x: 556, y: 214, angle: 76, scale: 0.8, tone: "light" },
  { x: 696, y: 132, angle: -52, scale: 1.06, tone: "dark" },
  { x: 682, y: 122, angle: -74, scale: 0.88, tone: "light" },
  { x: 714, y: 148, angle: -32, scale: 0.96, tone: "mid" },
  { x: 726, y: 168, angle: -14, scale: 1.02, tone: "dark" },
  { x: 736, y: 188, angle: 10, scale: 0.92, tone: "light" },
  { x: 718, y: 204, angle: 32, scale: 0.9, tone: "mid" },
  { x: 692, y: 214, angle: 46, scale: 0.86, tone: "dark" },
  { x: 662, y: 222, angle: 66, scale: 0.82, tone: "light" },
  { x: 626, y: 214, angle: 82, scale: 0.78, tone: "mid" },
]

function isZhSlug(slug?: string): boolean {
  if (!slug) return false
  return slug === "zh" || slug === "zh/index" || slug.startsWith("zh/")
}

const GardenTree: QuartzComponent = ({
  fileData,
  allFiles,
  displayClass,
}: QuartzComponentProps) => {
  const currentSlug = fileData.slug!
  const isZh = isZhSlug(currentSlug) || fileData.frontmatter?.lang === "zh"
  const langKey = isZh ? "zh" : "en"

  const resolvedNodes = TOPIC_NODES.map((node) => {
    const targetSlug = node.targetSlug?.[langKey]
    const prefix = node.countPrefix?.[langKey]
    const count = prefix
      ? allFiles.filter((f) => f.slug?.startsWith(prefix) && !f.slug.endsWith("/index")).length
      : 0
    const href = targetSlug ? resolveRelative(currentSlug, targetSlug) : undefined
    const effectiveStatus: NodeStatus =
      (node.status === "planted" || node.status === "sprout") && !href ? "seed" : node.status
    return {
      ...node,
      status: effectiveStatus,
      count,
      href,
      textLabel: node.label[langKey],
      textDesc: node.desc[langKey],
    }
  })

  const graphPayload = JSON.stringify({
    lang: langKey,
    nodes: Object.fromEntries(
      resolvedNodes.map((n) => [
        n.id,
        {
          label: n.textLabel,
          desc: n.textDesc,
          status: n.status,
          count: n.count,
          href: n.href ?? "",
        },
      ]),
    ),
    edges: DEPENDENCY_EDGES.map((e) => [e.u, e.v]),
  })

  return (
    <section
      class={classNames(displayClass, "garden-tree-hero")}
      data-lang={langKey}
      aria-label={isZh ? "TensorGarden 知识之树" : "TensorGarden Knowledge Tree"}
    >
      <p class="garden-tree-subtitle">
        {isZh
          ? "一座关于人工智能与机器学习的数字花园——沉淀核心直觉、数学推演与清晰图解。"
          : "A digital garden for artificial intelligence and machine learning—distilling core intuitions, mathematical derivations, and clean visual explanations."}
      </p>

      <div class="garden-tree-canvas-wrap">
        <svg
          class="garden-tree-svg"
          viewBox="0 0 840 500"
          role="img"
          aria-label={isZh ? "主题依赖知识树" : "Topic Dependency Knowledge Tree"}
        >
          <defs>
            {/* Soft watercolor-like edge feathering for canopy atmosphere */}
            <filter id="gt-soft-wash" x="-15%" y="-15%" width="130%" height="130%">
              <feGaussianBlur stdDeviation="16" />
            </filter>
            <filter id="gt-tier-blur" x="-15%" y="-15%" width="130%" height="130%">
              <feGaussianBlur stdDeviation="9" />
            </filter>

            {/* Sunlit crown glow */}
            <radialGradient id="gt-crown-glow" cx="50%" cy="28%" r="48%">
              <stop offset="0%" stop-color="var(--gt-amber)" stop-opacity="0.1" />
              <stop offset="50%" stop-color="var(--gt-leaf-mid)" stop-opacity="0.06" />
              <stop offset="100%" stop-color="var(--gt-leaf-mid)" stop-opacity="0" />
            </radialGradient>

            {/* Gentle radial underground soil wash (floats smoothly without a hard box edge) */}
            <radialGradient id="gt-soil-wash" cx="50%" cy="6%" r="58%">
              <stop offset="0%" stop-color="var(--gt-soil-top)" stop-opacity="0.11" />
              <stop offset="55%" stop-color="var(--gt-soil-top)" stop-opacity="0.045" />
              <stop offset="100%" stop-color="var(--gt-soil-top)" stop-opacity="0" />
            </radialGradient>

            {/* Soft edge-fading horizon stroke */}
            <linearGradient id="gt-horizon-grad" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stop-color="var(--gt-soil-line)" stop-opacity="0" />
              <stop offset="16%" stop-color="var(--gt-soil-line)" stop-opacity="0.45" />
              <stop offset="50%" stop-color="var(--gt-soil-line)" stop-opacity="0.78" />
              <stop offset="84%" stop-color="var(--gt-soil-line)" stop-opacity="0.45" />
              <stop offset="100%" stop-color="var(--gt-soil-line)" stop-opacity="0" />
            </linearGradient>

            {/* Organic warm-muted bark gradient from roots up into boughs */}
            <linearGradient id="gt-wood-grad" x1="0" y1="1" x2="0" y2="0">
              <stop offset="0%" stop-color="var(--gt-wood-deep)" />
              <stop offset="48%" stop-color="var(--gt-wood-mid)" />
              <stop offset="100%" stop-color="var(--gt-wood-light)" />
            </linearGradient>

            <linearGradient id="gt-root-grad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="var(--gt-wood-deep)" stop-opacity="0.96" />
              <stop offset="68%" stop-color="var(--gt-root-mid)" stop-opacity="0.72" />
              <stop offset="100%" stop-color="var(--gt-root-mid)" stop-opacity="0.28" />
            </linearGradient>

            {/* Clip underground wash below the gentle mossy hillock */}
            <clipPath id="gt-under-soil-clip">
              <path d="M 0 388 Q 210 364, 416 368 Q 626 364, 840 388 L 840 500 L 0 500 Z" />
            </clipPath>
          </defs>

          {/* 1. Atmospheric glow & Floating Earth Cross-Section */}
          <g class="gt-backdrop" aria-hidden="true">
            <ellipse cx="422" cy="166" rx="345" ry="150" fill="url(#gt-crown-glow)" />

            {/* Soft vignette soil wash beneath undulating hillock */}
            <g clip-path="url(#gt-under-soil-clip)">
              <ellipse cx="420" cy="396" rx="390" ry="116" fill="url(#gt-soil-wash)" />
            </g>

            {/* Mossy ground horizon curve */}
            <path
              d="M 48 384 Q 218 364, 416 368 Q 622 364, 792 384"
              fill="none"
              stroke="url(#gt-horizon-grad)"
              stroke-width="1.35"
            />

            {/* Delicate grass & moss tufts around the root collar */}
            <path
              d="M 344 371 Q 338 360, 331 356 M 352 371 Q 351 359, 355 352 M 360 370 Q 364 361, 369 357 M 472 370 Q 476 358, 483 353 M 482 371 Q 489 361, 496 359"
              fill="none"
              stroke="var(--gt-leaf-mid)"
              stroke-width="1.2"
              stroke-linecap="round"
              opacity="0.38"
            />
          </g>

          {/* 2. Unified Soft Botanical Canopy Silhouette (NO Venn-diagram bubble rings!) */}
          <g class="gt-canopy-atmosphere" aria-hidden="true">
            {/* Soft watercolor outer tree crown wash */}
            <path
              d="
                M 118 228
                C 82 204, 84 150, 128 124
                C 158 92, 224 88, 272 104
                C 298 62, 356 34, 424 34
                C 492 34, 548 64, 574 104
                C 626 88, 690 96, 722 130
                C 758 158, 756 206, 718 228
                C 674 252, 604 248, 550 226
                C 498 238, 352 240, 294 226
                C 236 250, 162 252, 118 228 Z
              "
              fill="var(--gt-canopy-wash)"
              filter="url(#gt-soft-wash)"
            />

            {/* Cohesive painterly foliage tier clusters (softly feathered so zero bubble seams show) */}
            <g filter="url(#gt-tier-blur)">
              <path
                d="M 114 212 C 98 182, 114 138, 162 128 C 204 108, 266 122, 286 156 C 302 188, 278 224, 224 228 C 168 232, 126 226, 114 212 Z"
                fill="var(--gt-canopy-tier)"
              />
              <path
                d="M 728 206 C 742 174, 722 132, 672 122 C 628 104, 568 120, 548 156 C 534 190, 564 224, 618 226 C 674 228, 714 222, 728 206 Z"
                fill="var(--gt-canopy-tier)"
              />
              <path
                d="M 304 128 C 296 80, 344 44, 422 44 C 498 44, 548 80, 540 128 C 532 172, 488 204, 422 204 C 356 204, 312 172, 304 128 Z"
                fill="var(--gt-canopy-tier)"
              />
              <path
                d="M 350 96 C 352 62, 386 44, 424 46 C 464 44, 496 66, 494 98 C 490 128, 458 144, 422 144 C 384 144, 348 126, 350 96 Z"
                fill="var(--gt-canopy-core)"
              />
            </g>
          </g>

          {/* 3. Seamless Unified Tree Silhouette: Roots -> Flared Trunk -> Asymmetric Boughs */}
          <g class="gt-wood-system" aria-hidden="true">
            {/* Underground tapering root tendrils (flowing seamlessly out of the trunk collar) */}
            {/* Left primary root curving organically through Linear Algebra (202,434) */}
            <path
              d="
                M 398 358
                C 374 384, 306 404, 202 432
                C 176 440, 152 452, 134 466
                C 158 456, 182 448, 206 440
                C 298 422, 366 406, 404 378 Z
              "
              fill="url(#gt-root-grad)"
            />
            <path
              d="M 278 416 C 266 436, 254 454, 240 472 M 336 398 C 328 420, 314 438, 298 454 M 198 436 C 184 450, 174 464, 168 478"
              fill="none"
              stroke="var(--gt-root-mid)"
              stroke-width="2"
              stroke-linecap="round"
              opacity="0.46"
            />

            {/* Center deep winding taproot through Probability (418,448) */}
            <path
              d="
                M 404 360
                C 408 394, 410 422, 414 448
                C 411 464, 400 476, 390 486
                C 404 478, 415 466, 419 454
                C 424 468, 434 478, 446 484
                C 436 473, 426 462, 422 448
                C 424 422, 427 394, 432 360 Z
              "
              fill="url(#gt-root-grad)"
            />
            <path
              d="M 412 406 C 392 424, 376 440, 362 458 M 422 414 C 444 430, 460 444, 474 462"
              fill="none"
              stroke="var(--gt-root-mid)"
              stroke-width="1.8"
              stroke-linecap="round"
              opacity="0.4"
            />

            {/* Right primary root curving organically through Optimization (632,430) */}
            <path
              d="
                M 432 358
                C 462 384, 534 402, 632 428
                C 658 436, 682 448, 702 462
                C 678 452, 654 444, 628 436
                C 536 418, 468 404, 428 378 Z
              "
              fill="url(#gt-root-grad)"
            />
            <path
              d="M 556 414 C 568 434, 580 452, 594 470 M 500 398 C 510 420, 522 436, 536 452 M 636 432 C 652 448, 662 462, 668 476"
              fill="none"
              stroke="var(--gt-root-mid)"
              stroke-width="2"
              stroke-linecap="round"
              opacity="0.46"
            />

            {/* Sculpted asymmetric organic trunk + staggered primary boughs (continuous, zero flat cut!) */}
            <path
              d="
                M 384 378
                C 396 356, 408 332, 412 302
                C 415 278, 410 264, 396 254
                C 356 238, 286 226, 214 200
                C 178 188, 142 174, 114 158
                C 146 168, 184 178, 222 190
                C 282 208, 344 218, 392 232
                C 402 235, 406 230, 404 216
                C 400 186, 400 152, 410 116
                C 414 100, 418 88, 424 76
                C 425 90, 424 104, 422 122
                C 420 154, 422 184, 430 208
                C 434 220, 442 222, 456 216
                C 502 198, 562 186, 618 172
                C 656 162, 694 152, 724 144
                C 696 158, 660 172, 622 186
                C 554 210, 492 224, 454 244
                C 444 256, 440 278, 440 304
                C 440 334, 444 358, 458 378
                C 444 376, 434 384, 418 384
                C 402 384, 394 376, 384 378 Z
              "
              fill="url(#gt-wood-grad)"
            />

            {/* Secondary organic tapering twigs sprouting gracefully from the boughs */}
            {/* Left twigs (avoiding CV label pocket at 192,164) */}
            <path
              d="M 284 212 C 266 184, 256 156, 254 130 M 162 178 C 146 160, 138 148, 134 138 M 174 184 C 148 196, 126 204, 106 210 M 298 216 C 284 222, 272 222, 260 218"
              fill="none"
              stroke="var(--gt-wood-mid)"
              stroke-width="3.6"
              stroke-linecap="round"
              opacity="0.9"
            />
            {/* Center & crown twigs (framing NLP & LLM cleanly with open sky above LLM) */}
            <path
              d="M 406 170 C 370 150, 342 130, 322 106 M 418 144 C 458 134, 492 122, 522 114 M 414 114 C 388 98, 370 86, 356 78 M 422 110 C 452 94, 474 82, 492 78"
              fill="none"
              stroke="var(--gt-wood-light)"
              stroke-width="3.2"
              stroke-linecap="round"
              opacity="0.88"
            />
            {/* Right twigs (avoiding RL label pocket at 648,150) */}
            <path
              d="M 554 198 C 568 170, 574 146, 572 124 M 684 162 C 700 146, 710 138, 716 132 M 664 172 C 694 184, 714 194, 730 202 M 540 204 C 556 210, 570 210, 582 206"
              fill="none"
              stroke="var(--gt-wood-mid)"
              stroke-width="3.6"
              stroke-linecap="round"
              opacity="0.9"
            />

            {/* Tactile bark-flow grain lines inside the trunk & boughs */}
            <path
              d="M 416 364 C 420 332, 422 296, 418 254 M 431 358 C 431 324, 432 288, 436 248 M 404 244 C 360 228, 306 218, 252 202 M 442 236 C 484 218, 534 204, 586 188"
              fill="none"
              stroke="var(--gt-bark-highlight)"
              stroke-width="1.35"
              stroke-linecap="round"
              opacity="0.32"
            />
          </g>

          {/* 4. Lush Clustered Botanical Leaves & Sunlit Crown Motes */}
          <g class="gt-foliage-leaves" aria-hidden="true">
            {BOTANICAL_LEAVES.map((leaf) => (
              <g
                transform={`translate(${leaf.x},${leaf.y}) rotate(${leaf.angle}) scale(${leaf.scale})`}
                class={`gt-leaf gt-leaf-${leaf.tone}`}
              >
                <path d="M 0 0 C 7 -7.5, 18.5 -8.5, 25 -2.5 C 18.5 4.2, 7.5 4.8, 0 0 Z" />
                <path d="M 2 0 Q 12 -1.6, 21 -2.3" class="gt-leaf-vein" />
              </g>
            ))}

            {/* Subtle warm sunlit pollen motes near the crown apex */}
            <circle cx="386" cy="48" r="2.1" class="gt-mote" />
            <circle cx="466" cy="48" r="1.9" class="gt-mote" />
            <circle cx="362" cy="62" r="1.5" class="gt-mote" opacity="0.6" />
            <circle cx="492" cy="64" r="1.6" class="gt-mote" opacity="0.65" />
            <circle cx="424" cy="30" r="1.8" class="gt-mote" opacity="0.65" />
          </g>

          {/* 5. Interactive Dependency Sap Veins (illuminated smoothly on hover/click) */}
          <g class="gt-dep-edges">
            {DEPENDENCY_EDGES.map((edge) => (
              <>
                <path
                  class={`gt-edge-base gt-edge-${edge.kind}`}
                  data-u={edge.u}
                  data-v={edge.v}
                  d={edge.d}
                />
                <path
                  class="gt-edge-flow"
                  data-flow-u={edge.u}
                  data-flow-v={edge.v}
                  d={edge.d}
                />
              </>
            ))}
          </g>

          {/* 6. Coarse-Grained Topic Nodes Perched Organically on the Tree */}
          <g class="gt-nodes">
            {resolvedNodes.map((node) => {
              const r =
                node.zone === "trunk"
                  ? 10.5
                  : node.zone === "crown"
                    ? 9.5
                    : node.status === "planted"
                      ? 9
                      : 7.5
              const labelX = node.x + (node.dx ?? 0)
              const labelY = node.y + node.dy

              const nodeVisual = (
                <>
                  <circle cx={node.x} cy={node.y} r={r + 9} class="gt-node-halo" />
                  {node.status === "bloom" && (
                    <circle cx={node.x} cy={node.y} r={r + 14} class="gt-bloom-ring" />
                  )}
                  <circle cx={node.x} cy={node.y} r={r} class="gt-node-core" />
                  {(node.status === "planted" || node.status === "bloom") && (
                    <circle cx={node.x} cy={node.y} r={r * 0.36} class="gt-node-inner" />
                  )}
                  <text
                    x={labelX}
                    y={labelY}
                    text-anchor={node.labelAlign}
                    class={`gt-node-label gt-label-${node.status}`}
                  >
                    {node.textLabel}
                  </text>
                  {node.count > 0 && (
                    <text
                      x={labelX}
                      y={labelY + 16}
                      text-anchor={node.labelAlign}
                      class="gt-node-count"
                    >
                      {isZh
                        ? `${node.count} 篇笔记`
                        : `${node.count} ${node.count === 1 ? "note" : "notes"}`}
                    </text>
                  )}
                </>
              )

              return node.href ? (
                <a
                  href={node.href}
                  class={`gt-node gt-status-${node.status} gt-clickable internal`}
                  data-node-id={node.id}
                  aria-label={`${node.textLabel} — ${node.textDesc}`}
                >
                  {nodeVisual}
                </a>
              ) : (
                <g
                  class={`gt-node gt-status-${node.status}`}
                  data-node-id={node.id}
                  tabindex={0}
                  role="button"
                  aria-label={`${node.textLabel} — ${node.textDesc}`}
                >
                  {nodeVisual}
                </g>
              )
            })}
          </g>
        </svg>

        {/* Minimal single-line hover caption */}
        <div class="garden-tree-bar">
          <div class="garden-tree-inspector" data-default="true">
            <span class="gt-insp-hint">
              {isZh ? "悬停查看依赖，点击进入目录" : "Hover to trace dependencies, click to explore"}
            </span>
          </div>
        </div>
      </div>

      <script
        type="application/json"
        class="garden-tree-data"
        dangerouslySetInnerHTML={{ __html: graphPayload }}
      />
    </section>
  )
}

GardenTree.afterDOMLoaded = gardenTreeScript
GardenTree.css = styles

export default (() => GardenTree) satisfies QuartzComponentConstructor
