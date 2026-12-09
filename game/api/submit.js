// api/submit.js: Vercel serverless function. The game POSTs each finished round here;
// this forwards it to the Google Apps Script web app, whose URL lives only in the
// SCRIPT_URL environment variable (set in Vercel → Settings → Environment Variables),
// so it never appears in the repo or in the browser.

export default async function handler(req, res) {
  if (req.method !== 'POST') {
    res.status(405).send('POST only');
    return;
  }
  const scriptUrl = process.env.SCRIPT_URL;
  if (!scriptUrl) {
    res.status(500).send('SCRIPT_URL is not set');
    return;
  }

  // Vercel parses text/plain bodies into a string and JSON bodies into an object.
  const body = typeof req.body === 'string' ? req.body : JSON.stringify(req.body);
  if (!body || body.length > 200_000) {
    res.status(400).send('bad body');
    return;
  }

  try {
    // Apps Script answers a POST with a redirect; fetch follows it to read the result.
    const upstream = await fetch(scriptUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'text/plain' },
      body,
      redirect: 'follow',
    });
    const text = await upstream.text();
    res.status(upstream.ok && text.trim() === 'ok' ? 200 : 502).send(upstream.ok ? text : 'upstream error');
  } catch (err) {
    res.status(502).send('upstream unreachable');
  }
}
