document.addEventListener("nav", () => {
  const buttons = document.querySelectorAll<HTMLButtonElement>(".lang-toggle")
  for (const btn of buttons) {
    const onClick = () => {
      const targetHref = btn.dataset.targetHref
      const targetLang = btn.dataset.targetLang
      if (!targetHref) return
      if (targetLang) {
        localStorage.setItem("lang", targetLang)
      }
      const targetUrl = new URL(targetHref, window.location.href)
      if (typeof window.spaNavigate === "function") {
        window.spaNavigate(targetUrl)
      } else {
        window.location.assign(targetUrl.toString())
      }
    }
    btn.addEventListener("click", onClick)
    window.addCleanup(() => btn.removeEventListener("click", onClick))
  }
})
