// Copy buttons for install commands and code snippets.
document.querySelectorAll("[data-copy-target]").forEach((button) => {
  button.addEventListener("click", async () => {
    const target = document.getElementById(button.dataset.copyTarget);
    if (!target) return;
    const text = target.textContent.trim();
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const area = document.createElement("textarea");
      area.value = text;
      document.body.appendChild(area);
      area.select();
      document.execCommand("copy");
      area.remove();
    }
    const original = button.textContent;
    button.textContent = "Copied";
    setTimeout(() => (button.textContent = original), 1600);
  });
});

// Terminal demo: types a command, prints the real-shaped output, cycles.
const SCENARIOS = [
  {
    label: "passing portrait",
    command: "photo-checker portrait.jpg",
    lines: [
      '<span class="key">"success"</span>: true,',
      '<span class="dim">"background_white_ratio_percent": 38.8, "faces_count": 1,</span>',
      '<span class="dim">"centering_horizontal_percent": 4.4, "eye_angle_degrees": -2.0</span>',
      '<span class="ok">exit 0</span> <span class="dim">— every check passed</span>',
    ],
  },
  {
    label: "tilted head",
    command: "photo-checker tilted.jpg",
    lines: [
      '<span class="key">"success"</span>: false, <span class="key">"code"</span>: <span class="bad">"tilt_right"</span>',
      '<span class="dim">"text": "Голова наклонена вправо", "debug_image_path": "outputs/cn_tilted.jpg"</span>',
      '<span class="bad">exit 1</span> <span class="dim">— rejection drawn on the photo</span>',
    ],
  },
  {
    label: "strict profile, whole batch",
    command: "photo-checker --profile document --mode collect_all studio/",
    lines: [
      '<span class="dim">image size, white background, face, face size, centering, tilt, sharpness</span>',
      '<span class="key">"failures"</span>: <span class="dim">[{"code": "background_not_white", …}]</span>',
      '<span class="bad">exit 1</span> <span class="dim">— every measurable rule reported, not just the first</span>',
    ],
  },
];

const body = document.getElementById("terminal-body");
const scenarioLabel = document.getElementById("term-scenario");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function renderScenario(scenario, typedCount) {
  const cursor = '<span class="cursor" aria-hidden="true"></span>';
  const typed = scenario.command.slice(0, typedCount);
  const done = typedCount >= scenario.command.length;
  const output = done ? "\n" + scenario.lines.join("\n") : "";
  body.innerHTML =
    '<span class="cmd">$ ' + typed + "</span>" + (done ? "" : cursor) + output;
  scenarioLabel.textContent = scenario.label;
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function play() {
  let index = 0;
  for (;;) {
    const scenario = SCENARIOS[index % SCENARIOS.length];
    for (let count = 0; count <= scenario.command.length; count++) {
      renderScenario(scenario, count);
      await sleep(14 + Math.random() * 22);
    }
    await sleep(2600);
    index += 1;
  }
}

if (body && scenarioLabel) {
  const forceStatic = new URLSearchParams(window.location.search).has("static");
  if (reducedMotion || forceStatic) {
    renderScenario(SCENARIOS[0], SCENARIOS[0].command.length);
  } else {
    play();
  }
}
