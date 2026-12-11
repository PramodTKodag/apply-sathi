// Behaviour of Internshala's full-page application form, shared by every form fixture.
window.submits = 0;
window.clicked = [];
let started = false;
document.addEventListener("click", (event) => window.clicked.push(event.target.id));
document.addEventListener("input", (event) => {
  started = true;
  const editor = event.target.closest(".ql-editor");
  if (editor) document.querySelector('textarea[name="cover_letter"]').value = editor.innerText;
});
document.addEventListener("change", (event) => {
  started = true;
  if (event.target.name === "confirm_availability") {
    const reason = document.querySelector('textarea[name="confirm_availability_textarea"]');
    reason.style.display = event.target.value === "no" ? "block" : "none";
  }
});
document.addEventListener("submit", async (event) => {
  event.preventDefault();
  window.submits += 1;
  const form = event.target;
  const response = await fetch(form.getAttribute("action"), { method: "POST", body: new FormData(form) });
  const result = await response.json();
  if (result.success) {
    started = false;
    if (window.submitNavigates) {
      location.href = result.successPage;
      return;
    }
    form.style.display = "none";
    document.body.insertAdjacentHTML(
      "beforeend",
      '<div id="similar_jobs_modal"><h3>Application sent!</h3>' +
        "<p>Apply to more opportunities to increase your chances of getting hired</p>" +
        '<button id="apply_to_similar" class="btn btn-primary">Apply to similar internships</button></div>'
    );
    document.getElementById("apply_to_similar").addEventListener("click", () => {
      window.similarClicked = true;
    });
  }
});
window.addEventListener("beforeunload", (event) => {
  if (started) {
    event.preventDefault();
    event.returnValue = "Your application is incomplete.";
  }
});
