// Embeddable chat bubble. A client adds ONE line to any website:
//   <script src="https://YOUR-SERVER/widget.js" defer></script>
(function () {
  const origin = new URL(document.currentScript.src).origin;   // where the assistant is hosted
  const btn = document.createElement('button');
  btn.textContent = '💬';
  btn.setAttribute('aria-label', 'Open policy assistant');
  Object.assign(btn.style, { position: 'fixed', right: '20px', bottom: '20px', width: '56px', height: '56px',
    borderRadius: '50%', border: '0', background: '#0b3d91', color: '#fff', fontSize: '24px',
    cursor: 'pointer', boxShadow: '0 4px 12px rgba(0,0,0,.25)', zIndex: 99999 });
  const frame = document.createElement('iframe');
  frame.src = origin + '/';
  frame.title = 'Policy assistant';
  Object.assign(frame.style, { position: 'fixed', right: '20px', bottom: '88px', width: '380px', height: '560px',
    maxWidth: 'calc(100vw - 40px)', border: '1px solid #ccd', borderRadius: '12px', display: 'none',
    boxShadow: '0 8px 24px rgba(0,0,0,.2)', zIndex: 99999, background: '#fff' });
  btn.onclick = () => { frame.style.display = frame.style.display === 'none' ? 'block' : 'none'; };
  document.body.append(frame, btn);
})();
