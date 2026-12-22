/**
 * Opening the editor's own window.
 *
 * Deliberately its own module, importing nothing: the workspace needs these two
 * functions in its header, and the surface they open — `CodeSurface`, which pulls in
 * `CodePanel` and the Monaco wrapper — is loaded on demand. If the workspace imported
 * them from there, the chunk would be fetched by every reader who merely *looked* at
 * the button, which is the cost the lazy boundary exists to avoid.
 */

/** The window name, per dataset, so asking twice focuses the one already open. */
function windowName(datasetId: string): string {
  return `mlbenchx-code-${datasetId}`;
}

export function codeWindowUrl(datasetId: string): string {
  const { origin, pathname } = window.location;
  return `${origin}${pathname}#/code/${datasetId}`;
}

/**
 * Try to open the editor in its own window.
 *
 * Returns the window, or `null` when the browser refused it — which is the caller's
 * signal to fall back to the dialog. A pop-up blocker throws nothing and reports
 * nothing; it returns null, or occasionally a window that is already closed, so both
 * count as a refusal.
 *
 * The window is opened **blank and then pointed at the URL**, rather than opened at the
 * URL directly. Some embedded browsers answer a blocked `window.open(url, …)` by
 * navigating the *current* page to that URL instead — so the reader loses the workspace
 * they were in and the fallback never runs, which is the opposite of what a refusal
 * should do. Handing `open` an empty URL leaves it nothing to navigate to, so a refusal
 * stays a refusal. Measured in the embedded browser this project is developed against,
 * where `window.open(url, …)` both returned null and replaced the workspace.
 *
 * Asking again for a window that is already open returns that window, already showing
 * the editor, so it is focused rather than reloaded — otherwise pressing the button
 * twice would throw away the reader's scroll position and cursor.
 */
export function openCodeWindow(datasetId: string): Window | null {
  const url = codeWindowUrl(datasetId);
  let opened: Window | null = null;
  try {
    opened = window.open("", windowName(datasetId), "popup=yes,width=1180,height=860");
  } catch {
    return null;
  }
  if (!opened || opened === window || opened.closed) return null;

  try {
    if (opened.location.href !== url) opened.location.replace(url);
  } catch {
    // A window we cannot read is a window we did not get. Treat it as a refusal rather
    // than handing back something the caller cannot drive.
    return null;
  }
  opened.focus();
  return opened;
}
