const zone = document.querySelector("#dropzone");

if (zone) {
  const input = zone.querySelector("input");
  const status = document.querySelector("#upload-status");
  const form = document.querySelector("#upload-form");

  function showSelection() {
    const file = input.files[0];
    status.hidden = !file;
    status.textContent = file ? `Đã chọn ${file.name}` : "";
  }

  input.addEventListener("change", showSelection);
  for (const event of ["dragenter", "dragover"]) {
    zone.addEventListener(event, (e) => {
      e.preventDefault();
      zone.classList.add("dragging");
    });
  }
  zone.addEventListener("dragleave", (e) => {
    if (!zone.contains(e.relatedTarget)) zone.classList.remove("dragging");
  });
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragging");
    if (e.dataTransfer.files.length) {
      const selection = new DataTransfer();
      selection.items.add(e.dataTransfer.files[0]);
      input.files = selection.files;
      showSelection();
    }
  });
  form.addEventListener("submit", () => {
    status.hidden = false;
    status.textContent = "Đang tách nền và tìm ảnh tương tự… Vui lòng chờ.";
  });
  const resultsTitle = document.querySelector("#results-title");
  if (resultsTitle) {
    resultsTitle.focus({ preventScroll: true });
    document.querySelector("#ket-qua").scrollIntoView();
  }
}
