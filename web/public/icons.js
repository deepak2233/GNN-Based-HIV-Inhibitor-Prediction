const icons = {
  atom: '<ellipse cx="12" cy="12" rx="11" ry="4.5" transform="rotate(45 12 12)"/><ellipse cx="12" cy="12" rx="11" ry="4.5" transform="rotate(-45 12 12)"/><circle cx="12" cy="12" r="1" />',
  star: '<path d="m10 3 2.6 6.4L19 12l-6.4 2.6L10 21l-2.6-6.4L1 12l6.4-2.6ZM19 2v6m-3-3h6"/>',
  rows: '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18M3 14h18M9 9v11"/>',
  graph: '<path d="M3 3v18h18M8 15V9m5 6V4m5 11v-4"/>',
  github:
    '<path d="M9 21v-3c-5.3 1.5-5.2-2.3-7-3m13 6v-3.5c0-.9-.2-1.6-.9-2 3.8-.4 6.9-1.8 6.9-7.1 0-1.3-.4-2.4-1.4-3.4.3-1 .3-2.1-.1-3.1-1.4 0-3.4 1.3-4 1.6a15 15 0 0 0-7 0C7.6 3 6 2 4.5 2c-.5 1.1-.5 2.2-.1 3.1a5 5 0 0 0-1.4 3.5c0 5.2 3.2 6.5 6.9 7-.6.3-.9 1-.9 2.4"/>',
  arrow: '<path d="m5 19 14-14M5 5h14v14"/>',
  right: '<path d="M3 12h18m-7-7 7 7-7 7"/>',
  flask: '<path d="M8 3h8m-6 0v7L4 19q-.6 2 2 2h12q2.6 0 2-2l-6-9V3M8 13h8"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
  reset: '<path d="M4 5v6h6M4 11a8 8 0 1 1 1 6"/>',
  rotate: '<path d="M7 16c-3-.8-5-2.3-5-4 0-3 4.5-5 10-5s10 2 10 5-4.5 5-10 5m3-4-4 4 4 4"/>',
  expand: '<path d="M4 9V4h5m6 0h5v5m0 6v5h-5M9 20H4v-5"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.3"/>',
  upload: '<path d="M3 15v5h18v-5M12 16V3m-6 6 6-6 6 6"/>',
};
export const icon = (k) =>
  '<i><svg viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.7" fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
  icons[k] +
  "</svg></i>";
document.querySelectorAll("[data-icon]").forEach((i) => (i.outerHTML = icon(i.dataset.icon)));
