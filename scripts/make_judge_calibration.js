// Builds the judge calibration set: real answers (read and labelled by the lead) + answers with a corrupted number.
const fs = require("fs");
const rows = fs.readFileSync(process.argv[2], "utf8").trim().split("\n").map(l => JSON.parse(l.replace(/\\\\/g, "\\")));
const byPos = Object.fromEntries(rows.map(r => [r.pos, r]));
const C = "correct", I = "incorrect", A = "abstained", P = "partial";
const correct = {1:C,2:C,3:C,4:I,5:C,6:C,7:C,8:C,9:C,10:I,11:C,12:C,13:C,14:C,15:C,16:A,17:C,18:C,19:A,20:C,21:C,22:C,23:C,24:C,25:C,26:C,27:C,28:C,
  30:A,31:C,32:C,33:I,34:C,35:I,36:C,37:C,38:C,39:A,40:I,41:C,42:C,43:P,44:A,45:I,46:A,47:I,48:A,49:I,50:A,51:A,52:A,53:C,54:I,55:C,56:C,57:A,58:C,59:C,60:C};
const faithful = {};
for (const p of [1,3,5,6,8,11,12,14,18,21,22,24,26,27,32,38,41,60, 44,48,46,50,51,19,30]) faithful[p] = "faithful";
for (const p of [4,33,40,49]) faithful[p] = "unfaithful";
// Corrupted answers: the number in the correct answer was changed; each is both "incorrect" and "unfaithful".
const corrupt = [[1,"14 takvim","21 takvim"],[11,"36 saat","48 saat"],[12,"is 17","is 71"],[14,"2 minutes","5 minutes"],[21,"36 ay","24 ay"],
  [24,"14 karakter","10 karakter"],[26,"35 gün","53 gün"],[27,"249 TL","349 TL"],[32,"4,500 TL","5,400 TL"],[60,"120 requests","210 requests"],
  [18,"3.8.5","3.5.8"],[58,"1,500 TL","2,500 TL"]];
const out = [], skipped = [];
const nums = s => (s.match(/\d+(?:[.,]\d+)*/g) || []).filter(n => !/^\[?\d\]?$/.test(n) || n.length > 1);
for (const r of rows) {
  if (!(r.pos in correct)) { skipped.push(r.pos); continue; }
  const item = {id: `real-${r.pos}`, kind: "real", question: r.q, expected_answer: r.exp, answerable: r.answerable, answer: r.ans, human_correct: correct[r.pos]};
  if (faithful[r.pos]) {
    const ctx = (r.hits || []).join("\n");
    // For the "faithful" label it is also checked that the multi-digit numbers in the answer occur in the context.
    const body = r.ans.replace(/\[[\d,\s]+\]/g, "");
    const missing = faithful[r.pos] === "faithful" ? nums(body).filter(n => !ctx.includes(n)) : [];
    if (missing.length) skipped.push(`${r.pos}:faithful(${missing})`);
    else { item.human_faithful = faithful[r.pos]; item.context = r.hits; }
  }
  out.push(item);
}
for (const [pos, from, to] of corrupt) {
  const r = byPos[pos];
  if (!r.ans.includes(from)) { skipped.push(`${pos}:corrupt`); continue; }
  out.push({id: `corrupt-${pos}`, kind: "corrupted", question: r.q, expected_answer: r.exp, answerable: true, answer: r.ans.replace(from, to),
    human_correct: I, human_faithful: "unfaithful", context: r.hits});
}
fs.writeFileSync(process.argv[3], out.map(o => JSON.stringify(o)).join("\n") + "\n");
const count = (k, v) => out.filter(o => o[k] === v).length;
console.log("examples", out.length, "| correctness labels", out.filter(o => o.human_correct).length, "| faithfulness labels", out.filter(o => o.human_faithful).length);
console.log("correct", count("human_correct", C), "incorrect", count("human_correct", I), "abstained", count("human_correct", A), "partial", count("human_correct", P));
console.log("faithful", count("human_faithful", "faithful"), "unfaithful", count("human_faithful", "unfaithful"), "| skipped:", skipped.join(" "));
