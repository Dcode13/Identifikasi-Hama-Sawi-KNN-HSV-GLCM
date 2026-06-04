document.addEventListener("DOMContentLoaded", function () {
  const fileInput = document.getElementById("fileInput");
  const preview = document.getElementById("clientPreview");
  const btnAnalyze = document.getElementById("btnAnalyze");
  const form = document.getElementById("uploadForm");
  const uploadArea = document.querySelector(".upload-area");
  const icon = document.querySelector(".upload-icon");
  const promptText = uploadArea.querySelector("h5");
  const dropZone = document.getElementById("dropZone");

  // Fungsi Trigger Input File saat Div diklik
  dropZone.addEventListener("click", function () {
    fileInput.click();
  });

  // Event Listener saat file dipilih melalui dialog
  fileInput.addEventListener("change", function () {
    previewFile(this);
  });

  // Fungsi Preview Gambar Client-Side
  function previewFile(input) {
    const file = input.files[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = function (e) {
        preview.src = e.target.result;
        preview.style.display = "block";

        // Ubah tampilan area upload agar lebih rapi saat ada gambar
        icon.style.display = "none";
        promptText.innerText = file.name; // Tampilkan nama file
        btnAnalyze.disabled = false; // Aktifkan tombol
      };
      reader.readAsDataURL(file);
    }
  }

  // --- FITUR DRAG & DROP ---

  // Mencegah default behavior browser
  ["dragenter", "dragover", "dragleave", "drop"].forEach((eventName) => {
    uploadArea.addEventListener(eventName, preventDefaults, false);
  });

  function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
  }

  // Tambah class 'dragover' saat file ditarik ke area
  uploadArea.addEventListener("dragover", () => {
    uploadArea.classList.add("dragover");
  });

  // Hapus class 'dragover' saat file keluar area
  uploadArea.addEventListener("dragleave", () => {
    uploadArea.classList.remove("dragover");
  });

  // Saat file dilepas (drop)
  uploadArea.addEventListener("drop", (e) => {
    uploadArea.classList.remove("dragover");
    const dt = e.dataTransfer;
    const files = dt.files;

    // Masukkan file ke input elemen
    fileInput.files = files;

    // Trigger preview
    previewFile(fileInput);
  });

  // --- LOADING STATE ---
  form.addEventListener("submit", function () {
    btnAnalyze.disabled = true;
    document.getElementById("btnText").innerText = "Menganalisa...";
    document.getElementById("loadingSpinner").classList.remove("d-none");
  });
});
