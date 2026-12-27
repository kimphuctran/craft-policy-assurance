"use strict";
(() => {
  const translations = window.CRAFT_TEXT;
  const rows = window.CRAFT_TAU;
  const select = document.getElementById("tolerance");
  const query = new URLSearchParams(location.search);
  let language = Object.hasOwn(translations, query.get("lang")) ? query.get("lang") : "en";

  function renderThreshold() {
    const text = translations[language];
    const tau = Number(select.value);
    const row = rows.find(item => Math.abs(item.tau - tau) < 1e-14);
    if (!row) throw new Error("Unknown saved tolerance");
    const total = row.all + row.replacement + row.unresolved;
    if (total !== 700) throw new Error("Incomplete saved threshold summary");
    document.getElementById("tau-statement").textContent = text[tau < 0 ? "tauNegative" : tau > 0 ? "tauPositive" : "tauZero"];
    document.getElementById("all-label").textContent = text[tau < 0 ? "allNegative" : "allNonnegative"];
    for (const [field, className] of [["all", "all"], ["replacement", "replacement"], ["unresolved", "unresolved"]]) {
      document.getElementById("count-" + field).textContent = String(row[field]);
      document.querySelector(".segment-" + className).style.width = (100 * row[field] / total) + "%";
    }
    document.getElementById("counts-bar").setAttribute("aria-label", `${text.barLabel}: τ = ${tau}; ${text[tau < 0 ? "allNegative" : "allNonnegative"]}: ${row.all}; ${text.replacementLabel}: ${row.replacement}; ${text.unresolvedLabel}: ${row.unresolved}.`);
    return { ...row, language, retention_itself_meets_threshold: tau >= 0 };
  }

  function renderLanguage(next, updateAddress = false) {
    if (!Object.hasOwn(translations, next)) throw new Error("Unsupported page language");
    language = next;
    const text = translations[language];
    document.documentElement.lang = language;
    document.title = text.pageTitle;
    document.querySelector('meta[name="description"]').setAttribute("content", text.meta);
    document.querySelectorAll("[data-i18n]").forEach(element => {
      const key = element.dataset.i18n;
      if (!Object.hasOwn(text, key)) throw new Error("Missing translation: " + key);
      element.textContent = text[key];
    });
    document.querySelectorAll("[data-i18n-label]").forEach(element => element.setAttribute("aria-label", text[element.dataset.i18nLabel]));
    document.querySelectorAll("[data-i18n-alt]").forEach(element => element.setAttribute("alt", text[element.dataset.i18nAlt]));
    document.querySelectorAll("[data-lang]").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.lang === language)));
    if (updateAddress) {
      const address = new URL(location.href);
      if (language === "en") address.searchParams.delete("lang");
      else address.searchParams.set("lang", language);
      history.replaceState(null, "", address);
    }
    renderThreshold();
  }

  document.querySelectorAll("[data-lang]").forEach(button => button.addEventListener("click", () => renderLanguage(button.dataset.lang, true)));
  select.addEventListener("change", renderThreshold);
  renderLanguage(language);
  window.CRAFT_LAB = Object.freeze({
    setLanguage: value => renderLanguage(value),
    setTolerance: value => {
      if (!rows.some(row => Math.abs(row.tau - Number(value)) < 1e-14)) throw new Error("Tolerance is not in the saved grid");
      select.value = String(Number(value));
      return renderThreshold();
    },
    getState: () => renderThreshold(),
    languageCodes: Object.freeze(Object.keys(translations)),
    thresholdRows: Object.freeze(rows.map(row => Object.freeze({ ...row })))
  });
})();
