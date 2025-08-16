async function fetchTitles() {
  const res = await fetch('/titles');
  const titles = await res.json();
  const sel = document.getElementById('titleSelect');
  sel.innerHTML = '';
  for (const item of titles) {
    const opt = document.createElement('option');
    opt.value = item.title;
    opt.textContent = item.title;
    sel.appendChild(opt);
  }
}

async function recommendByTitle() {
  const title = document.getElementById('titleSelect').value;
  const n = document.getElementById('n1').value || 10;
  const res = await fetch(`/recommend_by_title?title=${encodeURIComponent(title)}&n=${encodeURIComponent(n)}`);
  const data = await res.json();
  const list = document.getElementById('byTitleList');
  list.innerHTML = '';
  if (data.recommendations) {
    for (const r of data.recommendations) {
      const li = document.createElement('li');
      li.textContent = `${r.title} — ${r.genres} (sim: ${r.similarity.toFixed(3)})`;
      list.appendChild(li);
    }
  } else {
    list.innerHTML = `<li>${data.error || 'Unknown error'}</li>`;
  }
}

async function recommendByUser() {
  const userId = document.getElementById('userId').value;
  const n = document.getElementById('n2').value || 10;
  const res = await fetch(`/recommend_for_user?userId=${encodeURIComponent(userId)}&n=${encodeURIComponent(n)}`);
  const data = await res.json();
  const list = document.getElementById('byUserList');
  list.innerHTML = '';
  if (data.recommendations) {
    for (const r of data.recommendations) {
      const li = document.createElement('li');
      li.textContent = `${r.title} — ${r.genres}`;
      list.appendChild(li);
    }
  } else {
    list.innerHTML = `<li>${data.error || 'Unknown error'}</li>`;
  }
}

document.getElementById('byTitleBtn').addEventListener('click', recommendByTitle);
document.getElementById('byUserBtn').addEventListener('click', recommendByUser);
fetchTitles();
