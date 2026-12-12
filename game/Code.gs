// Google Apps Script: receives one finished round per POST (forwarded by api/submit.js) and
// appends it as a row in the "data" tab of the spreadsheet with SHEET_ID.
// Deploy: Deploy → New deployment → type "Web app", Execute as "Me", Who has access "Anyone"
//   → put the /exec URL in Vercel's SCRIPT_URL environment variable.

// The ID from the spreadsheet's URL: docs.google.com/spreadsheets/d/<SHEET_ID>/edit
const SHEET_ID = '';

const HEADER = ['received', 'playerId', 'nickname', 'practice', 'roundIndex', 'k', 'score',
                'nLayers', 'slumpedAt', 'nSteps', 'clientTime', 'json'];

function doPost(e) {
  const lock = LockService.getScriptLock();
  lock.waitLock(10000);   // avoid two simultaneous players writing to the same row
  try {
    const ss = SpreadsheetApp.openById(SHEET_ID);
    const sheet = ss.getSheetByName('data') || ss.insertSheet('data');
    if (sheet.getLastRow() === 0) sheet.appendRow(HEADER);

    const raw = e.postData.contents;
    const d = JSON.parse(raw);
    // Reject anything that isn't a real game log.
    if (!d || typeof d.playerId !== 'string' || !Array.isArray(d.log) || !d.cfg) {
      return ContentService.createTextOutput('rejected');
    }
    // Text starting with = + - @ would become a live formula in Sheets; prefix ' to keep it plain text.
    const safe = v => (typeof v === 'string' && /^[=+\-@]/.test(v)) ? "'" + v : v;
    sheet.appendRow([
      new Date(), d.playerId, d.nickname || '', d.practice, d.roundIndex, d.k, d.score,
      (d.layers || []).length, d.slumpedAt, (d.log || []).length, d.clientTime, raw,
    ].map(safe));
    return ContentService.createTextOutput('ok');
  } finally {
    lock.releaseLock();
  }
}

// Lets you check the deployment in a browser: opening the /exec URL should show "alive".
function doGet() {
  return ContentService.createTextOutput('alive');
}
