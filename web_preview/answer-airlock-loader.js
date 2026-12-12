/**
 * Optional ultra-light lazy loader (< 500 B gz) for /sim/answer-airlock/.
 * Defers loading answer-airlock.js until user click or viewport intersection.
 */
const root = document.querySelector('[data-answer-airlock-root][data-lazy="true"]');
if (root) {
  let loaded = false;
  const load = async () => {
    if (loaded) return;
    loaded = true;
    const modUrl = root.getAttribute('data-module-url') || './answer-airlock.js';
    const { mountAnswerAirlock } = await import(modUrl);
    await mountAnswerAirlock(root);
  };
  const trigger = root.querySelector('[data-answer-airlock-launch]');
  if (trigger) trigger.addEventListener('click', load, { once: true });
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        io.disconnect();
        load();
      }
    }, { rootMargin: '160px' });
    io.observe(root);
  }
}
