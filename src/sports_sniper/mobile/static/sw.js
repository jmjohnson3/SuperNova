const CACHE = 'supernova-shell-v12';
const SHELL = ['/', '/app.css', '/type.css', '/app.js', '/parlay.css', '/parlay.js', '/views.css', '/views.js', '/panels.js', '/today.js', '/odds-refresh.js', '/icon.svg', '/icon-192.png', '/icon-512.png', '/manifest.webmanifest'];
self.addEventListener('install', event => event.waitUntil(caches.open(CACHE).then(c => c.addAll(SHELL)).then(() => self.skipWaiting())));
self.addEventListener('activate', event => event.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k => k.startsWith('supernova-shell-') && k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', event => {
  const url = new URL(event.request.url);
  if (event.request.method !== 'GET' || url.origin !== self.location.origin || url.pathname.startsWith('/api/') || url.pathname === '/health') return;
  if (!SHELL.includes(url.pathname)) return;
  event.respondWith(fetch(event.request).catch(() => caches.match(url.pathname)));
});
function receipt(data, event) {
  if ((!data.delivery_id && !data.test_id) || !data.receipt_token) return Promise.resolve();
  return fetch('/api/receipt', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({delivery_id:data.delivery_id,test_id:data.test_id,receipt_token:data.receipt_token,event})}).catch(() => {});
}
self.addEventListener('push', event => {
  let data;
  try { data = event.data.json(); } catch { data = {}; }
  const expired = !data.expires_at || Date.parse(data.expires_at) <= Date.now();
  const title = expired ? 'SuperNova · expired paper quote' : (data.title || 'SuperNova');
  const body = expired ? 'This quote expired before receipt. Open the app to see current opportunities.' : data.body;
  event.waitUntil(Promise.all([self.registration.showNotification(title, {body,icon:'/icon-192.png',badge:'/icon-192.png',tag:data.tag || 'supernova',renotify:false,data}),receipt(data,'received')]));
});
self.addEventListener('notificationclick', event => {
  event.notification.close();
  const data = event.notification.data || {};
  const destination = new URL(data.url || '/', self.location.origin);
  const url = destination.origin === self.location.origin ? destination.href : self.location.origin;
  event.waitUntil(Promise.all([receipt(data,'opened'),self.clients.matchAll({type:'window',includeUncontrolled:true}).then(async windows => {
    const existing = windows.find(w => new URL(w.url).origin === self.location.origin);
    if (existing) { await existing.navigate(url); return existing.focus(); }
    return self.clients.openWindow(url);
  })]));
});
