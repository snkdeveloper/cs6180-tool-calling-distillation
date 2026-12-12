// Build the M2 progress deck as an editable PowerPoint: M2/slides.pptx
// Data: results/deck_data.json (python code/deck_data.py). Notes: M2/script.md (one section per slide).
// Run: NODE_PATH=<dir with pptxgenjs, react, react-dom, react-icons, sharp> node code/build_deck.js <apply_theme.js path>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(process.argv[2]);

const ROOT = path.resolve(__dirname, "..");
const D = JSON.parse(fs.readFileSync(path.join(ROOT, "results/deck_data.json"), "utf8"));
const N = D.numbers;
const OUT = path.join(ROOT, "M2/slides.pptx");
const LOGO = path.join(ROOT, "M2/assets/NU_seal_on_white.png");
const HEADSHOT = path.join(ROOT, "M2/assets/headshot_circle.png");

const THEME = {
  name: "NU Distillation",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "1A1A1A", lt1: "FFFFFF", dk2: "5F6368", lt2: "F5F5F5",
    accent1: "C8102E", accent2: "257DE0", accent3: "F47230", accent4: "00B894", accent5: "F2A600",
    accent6: "EE7FAC", hlink: "C8102E", folHlink: "5F6368",
  },
};
const HEX = { red: "C8102E", ink: "1A1A1A", muted: "5F6368", paper: "F5F5F5", line: "BDBDBD", green: "006C10",
  simple: "257DE0", multiple: "F47230", parallel: "00B894", parmult: "F2A600", irr: "EE7FAC" };

async function icon(Comp, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// speaker notes: one "**Slide k: ...**" section of script.md per slide
function notes() {
  const rd = path.join(ROOT, "M2/script_reading.md"); // prefer the marked-up reading copy for Presenter View
  const src = fs.existsSync(rd) ? rd : path.join(ROOT, "M2/script.md");
  const t = fs.readFileSync(src, "utf8").split("---").slice(1).join("---");
  // accepts "**Slide k: ...**" headings or the reading-copy "OPENING (..)" / "SLIDE k (..)" markers
  const parts = t.replace(/\bOPENING \(\d+:\d+-\d+:\d+\)/, "").split(/\*\*Slide \d+:[^*]*\*\*|\bSLIDE \d+ \(\d+:\d+-\d+:\d+\)/);
  return parts.slice(1).map((p) => p.trim().replace(/\s*\n\s*/g, " "));
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
  pres.author = "Sachet Kanchugar";
  pres.title = "How Much Training Data Does a Small Language Model Need to Replace a Large Language Model at Tool Calling?";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;
  const NOTES = notes();

  // ---------- layouts ----------
  pres.defineSlideMaster({
    title: "TITLE",
    background: { color: C.accent1 },
    objects: [
      { image: { x: 9.2, y: 0.28, w: 0.55, h: 0.55, path: LOGO, altText: "Northeastern University seal" } },
      { placeholder: { options: { name: "title", type: "title", x: 0.55, y: 1.2, w: 6.9, h: 2.1, fontSize: 30, bold: true,
          color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.55, y: 3.55, w: 6.9, h: 1.2, fontSize: 15,
          color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT",
    background: { color: C.background1 },
    margin: [0.4, 0.5, 0.45, 0.5],
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.25, w: 8.4, h: 0.65, fontSize: 28, bold: true,
          color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
      { image: { x: 9.2, y: 0.28, w: 0.55, h: 0.55, path: LOGO, altText: "Northeastern University seal" } },
      { text: { text: "Team 19  |  Sachet Kanchugar  |  CS6180 M2 progress", options: { x: 0.5, y: 5.22, w: 6, h: 0.25, fontSize: 9,
          color: C.text2, margin: 0 } } },
    ],
    slideNumber: { x: 6.7, y: 5.22, w: 0.5, h: 0.25, fontSize: 9, color: C.text2, align: "right" },
  });

  const ic = {
    user: await icon(fa.FaUser, HEX.ink), robot: await icon(fa.FaRobot, HEX.ink), cloud: await icon(fa.FaCloud, HEX.muted),
    laptop: await icon(fa.FaLaptop, HEX.red), phone: await icon(fa.FaMobileAlt, HEX.red),
    hospital: await icon(fa.FaHospital, HEX.red), bank: await icon(fa.FaUniversity, HEX.red), headset: await icon(fa.FaHeadset, HEX.red),
    db: await icon(fa.FaDatabase, HEX.ink), layers: await icon(fa.FaLayerGroup, HEX.ink), cloudR: await icon(fa.FaCloud, HEX.red),
    chip: await icon(fa.FaMicrochip, HEX.red), checks: await icon(fa.FaCheckDouble, HEX.ink),
    check: await icon(fa.FaCheck, HEX.green), times: await icon(fa.FaTimes, HEX.red), lock: await icon(fa.FaLock, HEX.muted),
    calendar: await icon(fa.FaCalendarAlt, HEX.red), dice: await icon(fa.FaDiceFive, HEX.red), clock: await icon(fa.FaClock, HEX.red),
    dollar: await icon(fa.FaDollarSign, HEX.red), checkSq: await icon(fa.FaCheckSquare, HEX.red), square: await icon(fa.FaRegSquare, HEX.muted),
  };
  const card = (s, name, x, y, w, h, opt = {}) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: opt.fill || C.background1 },
    line: { color: opt.line || HEX.line, width: opt.lw || 1 }, objectName: name });
  const txt = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: C.text1 }, o));
  const arrow = (s, x1, y1, x2, y2, color, name) => s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2),
    w: Math.abs(x2 - x1), h: Math.abs(y2 - y1), flipV: y2 < y1, line: { color, width: 2.5, endArrowType: "triangle" }, objectName: name });
  const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
    titleFontFace: "+mn-lt", legendFontFace: "+mn-lt", catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted };

  // ---------- 1. title ----------
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
  s.addText("How Much Training Data Does a Small Language Model Need to Replace a Large Language Model at Tool Calling?", { placeholder: "title" });
  s.addText([
    { text: "Team 19  |  Sachet Kanchugar", options: { bold: true, breakLine: true } },
    { text: "Khoury College of Computer Sciences, Northeastern University", options: { breakLine: true } },
    { text: "CS6180 Generative AI, Fall 2026  |  M2 progress presentation" },
  ], { placeholder: "body" });
  s.addImage({ path: HEADSHOT, x: 7.65, y: 1.3, w: 1.85, h: 1.85, altText: "Headshot of Sachet Kanchugar", objectName: "headshot" });
  txt(s, "Sachet Kanchugar", { x: 7.3, y: 3.28, w: 2.55, h: 0.3, fontSize: 13, bold: true, align: "center", color: C.background1 });
  s.addNotes(NOTES[0]);

  // Camera corner (PowerPoint Record cameo, bottom-right): nothing on content slides at x > CAM.x and y > CAM.y.
  // ---------- 2. introduction: the problem ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("Introduction: problem & solution", { placeholder: "title" });
  s.addImage({ data: ic.user, x: 0.6, y: 1.55, w: 0.55, h: 0.55, altText: "user" });
  txt(s, "user", { x: 0.45, y: 2.15, w: 0.85, h: 0.3, fontSize: 12, align: "center" });
  s.addImage({ data: ic.robot, x: 1.75, y: 1.5, w: 0.65, h: 0.65, altText: "AI agent" });
  txt(s, "AI agent", { x: 1.55, y: 2.15, w: 1.05, h: 0.3, fontSize: 12, align: "center" });
  arrow(s, 1.2, 1.83, 1.65, 1.83, HEX.line, "arrow user-agent");
  s.addImage({ data: ic.cloud, x: 3.55, y: 1.0, w: 0.75, h: 0.75, altText: "large model API" });
  txt(s, [{ text: "large model API", options: { breakLine: true } }, { text: "$ every call", options: { color: C.text2 } }],
    { x: 4.4, y: 1.05, w: 1.6, h: 0.6, fontSize: 12 });
  s.addImage({ data: ic.laptop, x: 3.45, y: 2.25, w: 0.6, h: 0.6, altText: "laptop" });
  s.addImage({ data: ic.phone, x: 4.05, y: 2.28, w: 0.5, h: 0.55, altText: "phone" });
  txt(s, [{ text: "small model on device", options: { breakLine: true } }, { text: "offline, private, cheap", options: { color: C.accent1 } }],
    { x: 4.65, y: 2.3, w: 1.75, h: 0.6, fontSize: 12 });
  arrow(s, 2.45, 1.7, 3.45, 1.4, HEX.muted, "arrow agent-cloud");
  arrow(s, 2.45, 1.95, 3.4, 2.45, HEX.red, "arrow agent-device");
  card(s, "claim card", 6.55, 1.0, 2.95, 1.95, { line: HEX.red, lw: 2 });
  txt(s, "10k–100k", { x: 6.65, y: 1.1, w: 2.75, h: 0.75, fontSize: 40, bold: true, color: C.accent1, align: "center" });
  txt(s, "examples Belcak et al. (2025) say a small model needs. Never measured.", { x: 6.75, y: 1.9, w: 2.55, h: 0.9,
    fontSize: 13, align: "center" });
  card(s, "problem card", 0.5, 3.3, 3.3, 1.35, { fill: C.background2, line: C.background2 });
  txt(s, [{ text: "Problem", options: { bold: true, color: C.accent1, fontSize: 15, breakLine: true } },
    { text: "Every tool call goes to a large paid model: cost per call, delay, and user data leaving the device." }],
  { x: 0.65, y: 3.4, w: 3.0, h: 1.15, fontSize: 13, valign: "top" });
  card(s, "solution card", 3.95, 3.3, 3.3, 1.35, { line: HEX.red, lw: 2 });
  txt(s, [{ text: "Solution", options: { bold: true, color: C.accent1, fontSize: 15, breakLine: true } },
    { text: "Distillation: a small 1.5B model learns from the large model's answers and runs on the device." }],
  { x: 4.1, y: 3.4, w: 3.0, h: 1.15, fontSize: 13, valign: "top" });
  s.addNotes(NOTES[1]);

  // ---------- 3. why it matters: who benefits, vision ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("Why it matters: who benefits", { placeholder: "title" });
  const ben = [[[ic.phone], "Offline assistants on phones and laptops"], [[ic.hospital, ic.bank], "Hospitals and banks: data stays in-house"],
    [[ic.headset], "Support teams: lower cost per call"]];
  ben.forEach(([ims, label], i) => {
    const x = 0.5 + i * 3.05;
    card(s, `benefit ${i + 1}`, x, 1.05, 2.85, 1.3, { fill: C.background2, line: C.background2 });
    ims.forEach((im, j) => s.addImage({ data: im, x: x + 0.2 + j * 0.48, y: 1.47, w: 0.42, h: 0.42, altText: label }));
    txt(s, label, { x: x + 0.25 + ims.length * 0.48, y: 1.15, w: 2.5 - ims.length * 0.48, h: 1.1, fontSize: 13, valign: "middle" });
  });
  card(s, "vision card", 0.5, 2.65, 6.7, 2.35, { line: HEX.red, lw: 2 });
  txt(s, [{ text: "The vision", options: { bold: true, color: C.accent1, fontSize: 16, breakLine: true } },
    { text: "Routine tool calls run on the device: private, offline, and nearly free.", options: { bold: true, fontSize: 17, breakLine: true } },
    { text: " ", options: { fontSize: 6, breakLine: true } },
    { text: "If a few thousand examples are enough, any team can turn its own logs into a small tool-calling model instead of paying for a large one forever." }],
  { x: 0.75, y: 2.8, w: 6.25, h: 2.1, fontSize: 14, valign: "top" });
  s.addNotes(NOTES[2]);

  // ---------- 4. objectives ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  s.addText("Objectives: question and hypothesis", { placeholder: "title" });
  card(s, "question card", 0.5, 1.05, 9.0, 0.85, { line: HEX.red, lw: 2 });
  txt(s, "How many examples written by a large teacher model does a 1.5B student need to call tools as well as the teacher, and does it depend on the kind of call?",
    { x: 0.7, y: 1.08, w: 8.6, h: 0.8, fontSize: 15, bold: true, valign: "middle" });
  txt(s, [{ text: "Objectives: ", options: { bold: true, color: C.accent1 } },
    { text: "(1) measure the learning curve for each kind of call; (2) test the untested 10k–100k claim." }],
  { x: 0.5, y: 1.98, w: 9.0, h: 0.32, fontSize: 13 });
  const kinds = [["Simple", HEX.simple, "“Weather in Boston?”", ["weather"]], ["Multiple", HEX.multiple, "“100 USD in euros?”", ["currency"]],
    ["Parallel", HEX.parallel, "“Boston + Paris weather?”", ["weather", "weather"]],
    ["Parallel multiple", HEX.parmult, "“Paris weather, 100 USD?”", ["weather", "currency"]], ["Irrelevance", HEX.irr, "“Who wrote Hamlet?”", []]];
  txt(s, "Five kinds of call (BFCL benchmark)", { x: 0.5, y: 2.42, w: 5.5, h: 0.3, fontSize: 13, bold: true });
  kinds.forEach(([name, col, req, chips], i) => {
    const y = 2.78 + i * 0.45;
    txt(s, name, { x: 0.5, y, w: 1.45, h: 0.36, fontSize: 12, bold: true, color: col, valign: "middle" });
    txt(s, req, { x: 1.95, y, w: 2.15, h: 0.36, fontSize: 12, valign: "middle" });
    if (!chips.length) txt(s, "no call", { x: 4.2, y, w: 1.0, h: 0.36, fontSize: 12, bold: true, color: col, valign: "middle" });
    chips.forEach((c, j) => {
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.2 + j * 0.98, y: y + 0.04, w: 0.9, h: 0.28, rectRadius: 0.14,
        fill: { color: col, transparency: 85 }, line: { color: col, width: 1.5 }, objectName: `chip ${name} ${j + 1}` });
      txt(s, c, { x: 4.2 + j * 0.98, y: y + 0.04, w: 0.9, h: 0.28, fontSize: 10, fontFace: "Courier New", align: "center", valign: "middle" });
    });
  });
  card(s, "hypothesis card", 6.2, 2.42, 3.3, 1.3, { fill: C.background2, line: C.background2 });
  txt(s, [
    { text: "Hypothesis", options: { bold: true, fontSize: 14, color: C.accent1, breakLine: true } },
    { text: "Simple calls matched within 2 points by 1k–2.5k examples; parallel calls never catch up." },
  ], { x: 6.35, y: 2.5, w: 3.0, h: 1.15, fontSize: 12, valign: "top" });
  s.addNotes(NOTES[3]);

  // ---------- 5. methods & pipeline ----------
  pres.addSection({ title: "Method" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
  s.addText("Methods & pipeline", { placeholder: "title" });
  const steps = [[ic.db, HEX.ink, "1. Data: 96,547 public requests"], [ic.layers, HEX.ink, "2. Nested subsets, 500 → 94k"],
    [ic.cloudR, HEX.red, "3. Teacher gpt-4o-mini writes answers"], [ic.chip, HEX.red, "4. Student Qwen2.5-1.5B + LoRA"],
    [ic.checks, HEX.ink, "5. Official BFCL scorer, 1,240 tests"]];
  steps.forEach(([im, col, lab], i) => {
    const cx = 1.1 + i * 1.95;
    s.addShape(pres.shapes.OVAL, { x: cx - 0.45, y: 1.1, w: 0.9, h: 0.9, fill: { color: C.background1 },
      line: { color: col, width: 2.5 }, objectName: `step ${i + 1} circle` });
    s.addImage({ data: im, x: cx - 0.24, y: 1.31, w: 0.48, h: 0.48, altText: lab });
    txt(s, lab, { x: cx - 0.85, y: 2.08, w: 1.7, h: 0.55, fontSize: 12, align: "center", valign: "top" });
    if (i < 4) arrow(s, cx + 0.52, 1.55, cx + 1.43, 1.55, HEX.line, `arrow step ${i + 1}`);
  });
  const defs = [["Distillation", "The large model's answers become the small model's training data."],
    ["LoRA", "Only small add-on weights are trained (1.2% of 1.54B), 2 epochs on one A100."],
    ["One factor changes", "Same call-type mix at every size. Baselines: teacher, untrained, 3 examples in prompt."]];
  defs.forEach(([h, b], i) => {
    const x = 0.5 + i * 2.27;
    card(s, `definition ${h}`, x, 2.9, 2.12, 2.1, { fill: C.background2, line: C.background2 });
    txt(s, [{ text: h, options: { bold: true, color: C.accent1, fontSize: 14, breakLine: true } }, { text: b }],
      { x: x + 0.15, y: 3.0, w: 1.85, h: 1.9, fontSize: 12, valign: "top" });
  });
  s.addNotes(NOTES[4]);

  // ---------- 6. progress: what's working ----------
  pres.addSection({ title: "Progress and results" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Progress and results" });
  s.addText("Progress: what's working", { placeholder: "title" });
  const tiles = [[N.NLabels, "requests labelled by the teacher"], ["$4.71", "total teacher cost (OpenAI)"],
    [String(D.n_student_runs), "students trained and scored"], ["$28", "total GPU cost (Modal)"]];
  tiles.forEach(([v, l], i) => {
    const x = 0.5 + i * 2.29;
    card(s, `stat ${i + 1}`, x, 0.98, 2.1, 0.98);
    txt(s, v, { x, y: 1.0, w: 2.1, h: 0.55, fontSize: 26, bold: true, color: C.accent1, align: "center" });
    txt(s, l, { x: x + 0.1, y: 1.53, w: 1.9, h: 0.36, fontSize: 11, align: "center", color: C.text2 });
  });
  txt(s, [{ text: "Screenshot: ", options: { bold: true, color: C.accent1 } }, { text: "real training log (Modal): run, GPU, seconds, $ cost, final loss" }],
    { x: 0.5, y: 2.04, w: 6.9, h: 0.28, fontSize: 12 });
  s.addImage({ path: path.join(ROOT, "results/screen_train.png"), x: 0.5, y: 2.34, w: 6.9, h: 6.9 * 311 / 1549,
    altText: "Terminal: Modal training log lines with run time, cost and final loss" });
  txt(s, "Implemented and working end to end", { x: 0.5, y: 3.8, w: 6.9, h: 0.28, fontSize: 12, bold: true, color: C.accent1 });
  const done = ["Data pipeline + test-leak check", "Teacher labelling (OpenAI API)", "LoRA training on Modal (A100)",
    "Official BFCL scoring, 5 call types", "23 students, 500 to 94k examples", "Upsampling test (instructor's idea)"];
  done.forEach((t, i) => {
    const x = 0.5 + Math.floor(i / 3) * 3.45, y = 4.12 + (i % 3) * 0.34;
    s.addImage({ data: ic.checkSq, x: x + 0.03, y: y + 0.05, w: 0.22, h: 0.22, altText: "done" });
    txt(s, t, { x: x + 0.35, y, w: 3.05, h: 0.32, fontSize: 12, valign: "middle" });
  });
  s.addNotes(NOTES[5]);

  // ---------- 7. results (native small multiples; slot 6 left for the camera) ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Progress and results" });
  s.addText("Results so far: gap to the teacher", { placeholder: "title" });
  s.addImage({ path: path.join(ROOT, "results/fig_heatmap.png"), x: 0.5, y: 1.0, w: 9.0, h: 9.0 * 1000 / 3250,
    altText: "Heatmap of student minus teacher accuracy by call type and training size" });
  card(s, "results key", 0.5, 3.9, 6.75, 1.1, { fill: C.background2, line: C.background2 });
  txt(s, [{ text: "How to read it: ", options: { bold: true, color: C.accent1 } },
    { text: "each cell is student accuracy minus teacher accuracy, in points. 0 means the student matches the teacher; darker red is further behind. Mean of 3 seeds (30k, 94k: 1 seed).", options: { breakLine: true } }],
  { x: 0.7, y: 3.97, w: 6.35, h: 0.96, fontSize: 12, valign: "middle" });
  s.addNotes(NOTES[6]);

  // ---------- 8. key insights ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Progress and results" });
  s.addText("Key insights", { placeholder: "title" });
  const ins = [["Parallel calls lag", "Parallel multiple reaches the teacher and multiple is within 2, but parallel is still 9 points behind at 94k. Training fixes the number of calls, not their arguments."],
    ["Simple was already there", "Training never improves on the untrained model, which already starts near the teacher. My hypothesis was wrong here."],
    ["Irrelevance copies the teacher", `The teacher calls a tool on ${N.TeacherIrrWrong}% of “no tool fits” requests. A hard mix (no-fit 2% → 10%) gives +10 points and beats 94k normal examples.`]];
  ins.forEach(([h, b], i) => {
    const y = 1.0 + i * 1.37;
    s.addShape(pres.shapes.OVAL, { x: 0.5, y: y + 0.1, w: 0.5, h: 0.5, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: `insight ${i + 1} badge` });
    txt(s, String(i + 1), { x: 0.5, y: y + 0.1, w: 0.5, h: 0.5, fontSize: 18, bold: true, color: C.background1, align: "center", valign: "middle" });
    txt(s, [{ text: h, options: { bold: true, fontSize: 14, breakLine: true } }, { text: b }],
      { x: 1.15, y, w: i === 2 ? 6.05 : 4.15, h: 1.25, fontSize: 12, valign: "top" });
  });
  const U = D.upsample;
  s.addChart(pres.charts.BAR, [{ name: "Irrelevance accuracy", labels: U.labels.map((l) => l.replace(" normal", "").replace(" hard mix", " hard")),
    values: U.values }],
    Object.assign({ x: 5.45, y: 0.95, w: 4.1, h: 2.75, barDir: "col",
      chartColors: U.labels.map((l) => l === "Untrained" ? HEX.line : (l.includes("hard") ? HEX.red : "6B6B6B")),
      showValue: true, dataLabelPosition: "inEnd", dataLabelFontSize: 10, dataLabelColor: "FFFFFF", dataLabelFormatCode: "0",
      valAxisMinVal: 50, valAxisMaxVal: 85, valAxisMajorUnit: 10, valAxisLabelFontSize: 9, catAxisLabelFontSize: 9,
      valGridLine: { color: "D9D9D9", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 35,
      showTitle: true, title: "Irrelevance accuracy (%): normal vs hard mix", titleFontSize: 11, titleColor: HEX.ink }, chartText));
  s.addNotes(NOTES[7]);

  // ---------- 9. plan: tasks, owner, dates ----------
  pres.addSection({ title: "Next steps" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Next steps" });
  s.addText("Plan for the final week", { placeholder: "title" });
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.ink } } });
  const rows = [["Ceiling check: does the student copy the teacher's mistakes?", "Sachet", "Dec 7–9", "Next"],
    ["Paired bootstrap 95% confidence intervals", "Sachet", "Dec 9–10", "Planned"],
    ["Gallery Q&A: ask 2 teams, answer questions", "Sachet", "Dec 7–14", "Planned"],
    ["Final report (NeurIPS format) + checklist", "Sachet", "Dec 10–14", "Planned"],
    ["Code release: repo + README", "Sachet", "Dec 13–14", "Planned"]];
  s.addTable([[hdr("Task"), hdr("Owner"), hdr("Dates"), hdr("Status")], ...rows.map((r) => r.map((c, j) =>
    ({ text: c, options: { color: j === 3 && c === "Next" ? HEX.red : HEX.ink, bold: j === 3 && c === "Next" } })))],
  { x: 0.5, y: 1.0, w: 9.0, colW: [5.2, 1.3, 1.3, 1.2], fontSize: 12, rowH: 0.42, valign: "middle",
    border: { type: "solid", pt: 0.75, color: "D9D9D9" }, fill: { color: "FFFFFF" }, fontFace: "Arial" });
  card(s, "owner note", 0.5, 3.75, 6.7, 1.25, { fill: C.background2, line: C.background2 });
  txt(s, [{ text: "Who: ", options: { bold: true, color: C.accent1 } },
    { text: "Team 19 is an individual project, so I (Sachet Kanchugar) own every task.", options: { breakLine: true } },
    { text: "Already done: ", options: { bold: true, color: C.accent1 } },
    { text: "data, all teacher labels, 23 students, the upsampling test, poster and video." }],
  { x: 0.7, y: 3.85, w: 6.3, h: 1.05, fontSize: 12, valign: "middle" });
  s.addNotes(NOTES[8]);

  // ---------- 10. expected challenges + close ----------
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Next steps" });
  s.addText("Expected challenges", { placeholder: "title" });
  const chal = [[ic.dice, "Irrelevance accuracy moves ±3 points between seeds", "Paired bootstrap CIs before claiming any difference"],
    [ic.clock, "30k and 94k were trained once (one seed)", "Flag them as single-seed; CIs over test items"],
    [ic.dollar, "GPU credit nearly used ($28 of $30)", "No new training; the remaining work is analysis"],
    [ic.times, "Teacher is wrong on half of no-fit requests", "Ceiling check separates copied mistakes from real gaps"]];
  txt(s, "Challenge", { x: 0.95, y: 0.98, w: 3.2, h: 0.3, fontSize: 12, bold: true, color: C.text2 });
  txt(s, "Mitigation", { x: 4.35, y: 0.98, w: 3.0, h: 0.3, fontSize: 12, bold: true, color: C.text2 });
  chal.forEach(([im, c, m], i) => {
    const y = 1.32 + i * 0.6;
    card(s, `challenge ${i + 1}`, 0.5, y, 6.85, 0.52, { fill: C.background2, line: C.background2 });
    s.addImage({ data: im, x: 0.6, y: y + 0.13, w: 0.26, h: 0.26, altText: "challenge" });
    txt(s, c, { x: 0.95, y, w: 3.25, h: 0.52, fontSize: 12, valign: "middle" });
    txt(s, "→ " + m, { x: 4.25, y, w: 3.05, h: 0.52, fontSize: 12, valign: "middle", color: C.accent1 });
  });
  txt(s, [{ text: "Thank you!", options: { bold: true, fontSize: 22, color: C.accent1, breakLine: true } },
    { text: "Questions are welcome in the gallery. Team 19, Sachet Kanchugar." }],
  { x: 0.5, y: 3.85, w: 6.85, h: 1.15, fontSize: 13, valign: "middle" });
  s.addNotes(NOTES[9]);

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT, "slides:", 10, "notes sections:", NOTES.length);
})();
