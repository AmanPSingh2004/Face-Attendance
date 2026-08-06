const out = document.getElementById("out");

document.getElementById("btn").addEventListener("click", async () => {
  out.textContent = "Loading...";
  const text = document.getElementById("text").value;

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });

  const data = await res.json();
  out.textContent = JSON.stringify(data, null, 2);
});

document.getElementById("btnFile").addEventListener("click", async () => {
  const f = document.getElementById("file").files[0];
  if (!f) {
    out.textContent = "Choose a file first.";
    return;
  }

  out.textContent = "Uploading...";
  const fd = new FormData();
  fd.append("file", f);

  const res = await fetch("/api/predict-file", {
    method: "POST",
    body: fd
  });

  const data = await res.json();
  out.textContent = JSON.stringify(data, null, 2);
});
