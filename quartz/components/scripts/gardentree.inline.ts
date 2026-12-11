interface TreeNodeInfo {
  label: string
  desc: string
  status: "planted" | "sprout" | "seed" | "bloom"
  count: number
  href: string
}

interface TreeGraphPayload {
  lang: "zh" | "en"
  nodes: Record<string, TreeNodeInfo>
  edges: [string, string][]
}

document.addEventListener("nav", () => {
  const heroes = document.querySelectorAll<HTMLElement>(".garden-tree-hero")
  for (const hero of heroes) {
    const dataEl = hero.querySelector<HTMLScriptElement>("script.garden-tree-data")
    const svg = hero.querySelector<SVGSVGElement>("svg.garden-tree-svg")
    const inspector = hero.querySelector<HTMLElement>(".garden-tree-inspector")
    if (!dataEl || !svg || !inspector) continue

    let payload: TreeGraphPayload
    try {
      payload = JSON.parse(dataEl.textContent || "{}") as TreeGraphPayload
    } catch {
      continue
    }

    const defaultHtml = inspector.innerHTML

    const getReachable = (startId: string, dir: "up" | "down"): Set<string> => {
      const visited = new Set<string>()
      const stack = [startId]
      while (stack.length > 0) {
        const cur = stack.pop()!
        for (const [u, v] of payload.edges) {
          if (dir === "up" && v === cur && !visited.has(u)) {
            visited.add(u)
            stack.push(u)
          }
          if (dir === "down" && u === cur && !visited.has(v)) {
            visited.add(v)
            stack.push(v)
          }
        }
      }
      return visited
    }

    const nodeEls = Array.from(svg.querySelectorAll<SVGElement>(".gt-node"))
    const baseEdgeEls = Array.from(svg.querySelectorAll<SVGPathElement>(".gt-edge-base"))
    const flowEdgeEls = Array.from(svg.querySelectorAll<SVGPathElement>(".gt-edge-flow"))

    let lockedId: string | null = null

    const clearHighlight = () => {
      for (const el of nodeEls) {
        el.classList.remove("is-selected", "is-up", "is-down", "is-dimmed")
      }
      for (const el of baseEdgeEls) {
        el.classList.remove("is-up", "is-down")
      }
      for (const el of flowEdgeEls) {
        el.classList.remove("is-up", "is-down")
      }
      inspector.innerHTML = defaultHtml
    }

    const highlight = (id: string) => {
      const info = payload.nodes[id]
      if (!info) return

      const up = getReachable(id, "up")
      const down = getReachable(id, "down")
      const active = new Set<string>([id, ...up, ...down])

      for (const el of nodeEls) {
        const nid = el.dataset.nodeId || ""
        el.classList.remove("is-selected", "is-up", "is-down", "is-dimmed")
        if (!active.has(nid)) {
          el.classList.add("is-dimmed")
        } else if (nid === id) {
          el.classList.add("is-selected")
        } else if (up.has(nid)) {
          el.classList.add("is-up")
        } else if (down.has(nid)) {
          el.classList.add("is-down")
        }
      }

      const markEdge = (el: SVGPathElement, u: string, v: string) => {
        const onUp = (up.has(u) || u === id) && (up.has(v) || v === id) && (v === id || up.has(v))
        const onDown =
          (down.has(u) || u === id) && (down.has(v) || v === id) && (u === id || down.has(u))
        el.classList.toggle("is-up", onUp)
        el.classList.toggle("is-down", !onUp && onDown)
      }

      for (const el of baseEdgeEls) {
        markEdge(el, el.dataset.u || "", el.dataset.v || "")
      }
      for (const el of flowEdgeEls) {
        markEdge(el, el.dataset.flowU || "", el.dataset.flowV || "")
      }

      const cta = info.href ? `<span class="gt-insp-cta">→</span>` : ""

      inspector.innerHTML = `
        <span class="gt-insp-title">${info.label}</span>
        <span class="gt-insp-sep">·</span>
        <span class="gt-insp-desc">${info.desc}</span>${cta}
      `
    }

    const cleanups: (() => void)[] = []

    for (const el of nodeEls) {
      const id = el.dataset.nodeId
      if (!id) continue

      const onEnter = () => highlight(id)
      const onLeave = () => {
        if (lockedId) highlight(lockedId)
        else clearHighlight()
      }
      const onFocus = () => highlight(id)
      const onBlur = () => {
        if (lockedId) highlight(lockedId)
        else clearHighlight()
      }
      const onClick = (e: MouseEvent) => {
        const info = payload.nodes[id]
        // Non-linked seed/bloom nodes toggle locked highlight on click
        if (!info?.href) {
          e.stopPropagation()
          lockedId = lockedId === id ? null : id
          if (lockedId) highlight(lockedId)
          else clearHighlight()
        }
      }

      el.addEventListener("mouseenter", onEnter)
      el.addEventListener("mouseleave", onLeave)
      el.addEventListener("focus", onFocus)
      el.addEventListener("blur", onBlur)
      el.addEventListener("click", onClick)

      cleanups.push(() => {
        el.removeEventListener("mouseenter", onEnter)
        el.removeEventListener("mouseleave", onLeave)
        el.removeEventListener("focus", onFocus)
        el.removeEventListener("blur", onBlur)
        el.removeEventListener("click", onClick)
      })
    }

    const onSvgClick = () => {
      if (lockedId) {
        lockedId = null
        clearHighlight()
      }
    }
    svg.addEventListener("click", onSvgClick)
    cleanups.push(() => svg.removeEventListener("click", onSvgClick))

    window.addCleanup(() => {
      for (const fn of cleanups) fn()
    })
  }
})
