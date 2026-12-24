function applyThemeState() {
  const isLight = localStorage.getItem("theme") === "light";
  document.body.classList.toggle("light", isLight);
  document.querySelectorAll(".theme-aware-table").forEach((tbl) => {
    tbl.classList.toggle("table-dark", !isLight);
  });
}

function toggleTheme() {
  const nextIsLight = !document.body.classList.contains("light");
  localStorage.setItem("theme", nextIsLight ? "light" : "dark");
  applyThemeState();
}

document.addEventListener("DOMContentLoaded", () => {
  applyThemeState();
  document.querySelectorAll(".toast").forEach((el) => {
    const toast = new bootstrap.Toast(el, { delay: 4500 });
    toast.show();
  });
});
