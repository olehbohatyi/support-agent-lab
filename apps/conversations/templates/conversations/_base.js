const $ = (id) => document.getElementById(id);
// The token lives in this variable and in the input field, nowhere else: a reload forgets it.
let token = "";

// All text goes in through textContent: replies and traces are never parsed as HTML.
function el(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children.filter((child) => child !== null && child !== ""));
  return node;
}

function notice(text, isError = false) {
  $("notice").textContent = text;
  $("notice").className = "small " + (isError ? "error" : "muted");
}

async function request(method, path, body, headers = {}) {
  let response;
  try {
    response = await fetch("/api/v1" + path, {
      method,
      headers: { Authorization: "Bearer " + token, "Content-Type": "application/json", ...headers },
      body: body ? JSON.stringify(body) : undefined,
      credentials: "omit",
    });
  } catch {
    throw new Error("The server did not answer. Is it running?");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(response.status + ": " + (data.detail || JSON.stringify(data)));
  return data;
}

const seconds = (ms) => (ms / 1000).toFixed(1) + " s";
