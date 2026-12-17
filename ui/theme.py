"""Light editorial theme for the basketball video review workspace.

All styles stay local so the workspace also works without Internet access.
"""

HEAD_HTML = '''
<style>
:root {
  --q-primary: #e56b36;
  --q-secondary: #394e48;
  --bg-canvas: #f5f3ee;
  --bg-surface: #ffffff;
  --bg-elevated: #eeeee8;
  --border-subtle: #e4e3dc;
  --border-strong: #d2d3ca;
  --text-primary: #252b28;
  --text-secondary: #69716a;
  --text-tertiary: #8b928a;
  --accent: #e56b36;
  --accent-hover: #d75d29;
  --accent-muted: #fff0e7;
  --accent-cool: #53756a;
  --accent-cool-muted: #edf3ef;
  --ok: #3b8062;
  --err: #b55b4b;
  --busy: #53756a;
  /* ===== 尺寸阶梯（P1）=====
     审核台等紧凑区域一律引用这些令牌，不再写裸数值：
     控件高度 22(页头微件) / 24(次要) / 28(主操作) / 32(宽松)
     字号 10.5(说明) / 11(控件与标签) / 13(正文) */
  --ctl-h-xs: 22px;
  --ctl-h-sm: 24px;
  --ctl-h: 28px;
  --ctl-h-lg: 32px;
  --fs-xs: 10.5px;
  --fs-sm: 11px;
  --fs-md: 13px;
  --radius-sm: 5px;
  --radius: 6px;
  --radius-lg: 10px;
  --gap-xs: 4px;
  --gap: 6px;
  /* ===== 语义色（P2）=====
     内联样式只引用这些，不再写裸 #hex / rgba：
       --ok/--err/--warn     基础语义色（文字、图标）
       --*-soft              强调色（比基础色更亮，用于"待定/通过"徽章）
       --*-border            1px 描边
       --*-weak              12% 淡底 */
  --warn: #a9782f;
  --warn-soft: #f59e0b;
  --warn-border: rgba(245, 158, 11, 0.45);
  --warn-weak: rgba(245, 158, 11, 0.12);
  --ok-soft: #22c55e;
  --ok-border: rgba(34, 197, 94, 0.5);
  --ok-weak: rgba(34, 197, 94, 0.12);
  --err-soft: #ef4444;
  --err-border: rgba(239, 68, 68, 0.5);
  --err-weak: rgba(239, 68, 68, 0.12);
  --info: #4f8cff;
  --info-soft: #a8c6ff;
  --info-border: rgba(79, 140, 255, 0.45);
  --info-weak: rgba(79, 140, 255, 0.14);
  --on-accent: #171412;
  --accent-border: #ecb79a;
  --accent-weak: rgba(229, 107, 54, 0.12);
  --font-sans: 'Segoe UI Variable Text', 'Segoe UI', -apple-system,
    BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', sans-serif;
  --font-mono: 'Cascadia Mono', 'SF Mono', Consolas, Menlo, monospace;
}
* { box-sizing: border-box; }
body {
  margin: 0; overflow: hidden; background: var(--bg-canvas) !important;
  color: var(--text-primary); font-family: var(--font-sans);
  -webkit-font-smoothing: antialiased; font-feature-settings: 'tnum' 1;
}
.nicegui-content { max-width: 100% !important; padding: 0 !important; }
.nicegui-content, .q-field, .q-table, .q-btn, .q-item { font-family: var(--font-sans); }
.font-mono, [class*='font-mono'] { font-family: var(--font-mono) !important; font-variant-numeric: tabular-nums; }
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #c8cdc5; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #a6afa4; }

/* Quasar's important utility colors need to be overridden in their own layer. */
@layer quasar_importants {
  .app-shell .q-btn {
    color: var(--text-secondary) !important; background: transparent !important;
    box-shadow: none !important;
  }
  .app-shell .q-btn:is(.intro-import, .detect-action, .export-action, .source-load-action, .batch-detect-action) {
    color: #fff !important; background: var(--accent) !important; border-color: var(--accent) !important;
  }
  .app-shell .q-btn:is(.intro-import, .detect-action, .export-action, .source-load-action, .batch-detect-action):not(:disabled):not(.disabled):not([aria-disabled='true']):hover {
    background: var(--accent-hover) !important;
  }
  .app-shell .q-btn.score-idle {
    color: #59635a !important; background: #f3f5f0 !important; border-color: #dfe4da !important;
  }
  .app-shell .q-btn.score-selected {
    color: var(--accent) !important; background: var(--accent-muted) !important; border-color: var(--accent-border) !important;
  }
  .app-shell .q-btn.review-reject {
    color: #a3594d !important; background: #fff9f6 !important; border-color: #e5c9be !important;
  }
  .app-shell .q-btn.queue-filter.filter-active {
    color: #b75328 !important; background: #fff0e7 !important; border-color: var(--accent-border) !important;
  }
  .app-shell .q-btn:is(:disabled, .disabled, [aria-disabled='true']),
  .app-shell .q-btn.queue-filter.filter-active:is(:disabled, .disabled, [aria-disabled='true']) {
    color: #a8aea4 !important; background: #f0f1eb !important; border-color: #e4e7df !important; opacity: 1 !important;
  }
}
.q-btn { border-radius: 7px; box-shadow: none; transition: background .15s, color .15s, border-color .15s; }
.q-btn:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
.q-btn:not(:disabled):not(.disabled):hover { background-color: rgba(33, 49, 39, .04); }
.q-btn__content { line-height: 1.3; }
.q-dark, .q-card--dark, .q-dialog .q-card, .q-menu { color: var(--text-primary) !important; background: var(--bg-surface) !important; }
.q-menu { border: 1px solid var(--border-subtle); border-radius: 9px; box-shadow: 0 8px 30px #26392918; }
.q-dialog .q-card { border: 1px solid var(--border-subtle); border-radius: 12px; }
.q-item--dark { color: var(--text-primary) !important; }
.q-field--dark .q-field__control, .q-field--dark .q-field__native,
.q-field--dark .q-field__input, .q-field--dark .q-field__marginal,
.q-field--dark .q-field__label, .q-field--dark .q-field__messages { color: var(--text-secondary) !important; }
.q-field__native, .q-field__input { color: var(--text-primary) !important; }
.q-field__control { border-radius: 7px !important; }
.q-field--outlined .q-field__control:before { border-color: #d9ded4 !important; }
.q-field--outlined .q-field__control:hover:before { border-color: #aab5a5 !important; }
.q-field--outlined.q-field--focused .q-field__control:after { border-color: var(--accent) !important; }
.q-field--outlined.q-field--focused .q-field__label { color: var(--accent) !important; }
.q-field--dark .q-field__bottom { color: var(--text-secondary); }
.q-expansion-item__header { white-space: nowrap; }
.q-expansion-item--expanded > div > .q-item { background: #f5f6f1; }
.q-linear-progress__track { background: #dfe4da !important; }
.q-linear-progress__model { background: var(--accent) !important; box-shadow: none; }
.btn-accent-outline:hover { border-color: var(--accent); color: var(--accent); }

/* A quiet white masthead leaves the video and actions in charge. */
.app-shell {
  position: fixed; inset: 0; z-index: 0; display: flex; flex-direction: column;
  width: 100%; height: 100dvh; min-width: 0; overflow: hidden; background: var(--bg-canvas);
}
.app-shell .q-page, .app-shell > .nicegui-content { padding: 0 !important; }
.app-topbar {
  flex: 0 0 68px; min-height: 68px; min-width: 0;
  display: flex; align-items: center; flex-wrap: nowrap !important; gap: 14px;
  padding: 0 24px; background: #fff; border-bottom: 1px solid var(--border-subtle);
}
.studio-brand { display: flex; align-items: center; flex: 0 0 auto; gap: 10px; min-width: 0; margin-right: 16px; }
.studio-brand img { width: 32px; height: 32px; border-radius: 7px; box-shadow: none; }
.studio-title { color: #26332b; font-size: 16px; line-height: 1.25; font-weight: 750; letter-spacing: -.015em; white-space: nowrap; }
.workspace-eyebrow { color: #8a9588; font-size: 10px; line-height: 1.5; font-weight: 650; letter-spacing: .13em; text-transform: uppercase; }
.file-info { flex: 0 1 260px; min-width: 0; max-width: 260px; overflow: hidden; border-left: 1px solid var(--border-subtle); padding-left: 20px; }
.app-topbar .q-btn { flex-shrink: 0; min-height: 36px; border-radius: 7px; }
.app-topbar .detect-action { padding: 7px 17px; font-weight: 650; }
.app-topbar .import-action { width: 34px; min-width: 34px; padding: 4px; }
.app-topbar .meta-pill { padding: 3px 6px; border: 0; border-radius: 0; background: transparent; color: #929b8e; font-size: 11px; }
.app-topbar .pending-pill { margin-left: auto; }
.app-workspace {
  flex: 1 1 auto; min-width: 0; min-height: 0; display: grid !important;
  align-items: stretch !important; gap: 0;
  grid-template-columns: minmax(0, 1fr) 352px;
  grid-template-rows: minmax(0, 1fr) 170px;
  grid-template-areas: 'focus queue' 'console queue';
}
.app-workspace > .review-focus { grid-area: focus; }
.app-workspace > .review-console {
  grid-area: console; justify-self: center; align-self: center;
  width: min(760px, calc(100% - 32px)); height: calc(100% - 16px);
  border: 1px solid var(--border-subtle); border-radius: 10px;
  background: #fff; overflow: hidden;
}
.app-workspace > .clip-queue { grid-area: queue; border-left: 1px solid var(--border-subtle); background: #fff; }
.app-pane { min-width: 0; min-height: 0; height: 100%; display: flex; flex-direction: column; gap: 0; overflow: hidden; background: var(--bg-canvas); }
.app-pane.center, .app-pane.review-focus { position: relative; border: 0; }
.app-pane-head { flex: 0 0 auto; min-width: 0; padding: 14px 18px 12px; border-bottom: 1px solid var(--border-subtle); background: #fff; }

/* Import is a real home screen, rather than an empty black player. */
.workspace-empty .file-info, .workspace-empty .app-topbar .meta-pill,
.workspace-empty .pending-pill, .workspace-empty .detect-action,
.workspace-empty .import-action { display: none !important; }
.workspace-empty .app-topbar .studio-brand { margin-right: auto; }
.workspace-empty .app-workspace {
  display: block !important; overflow-y: auto; overflow-x: hidden; background: var(--bg-canvas);
}
.workspace-empty .clip-queue, .workspace-empty .review-console,
.workspace-empty .frame-tools { display: none !important; }
.workspace-empty .review-focus { height: 100%; min-height: 650px; background: var(--bg-canvas); overflow: visible; }
.workspace-empty .video-stage { flex: 1 0 auto; min-height: 100%; padding: 0 !important; overflow: visible !important; background: transparent; }
.review-focus.is-empty .video-stage > :not(.workspace-intro) { display: none !important; }
.workspace-intro { width: 100%; min-height: 100%; display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 48px 36px 32px; }
.welcome-layout { display: flex !important; flex-direction: column; align-items: stretch; gap: 0; width: min(1180px, 100%); }
.welcome-hero { display: grid !important; grid-template-columns: minmax(0, 1fr) minmax(0, .96fr); align-items: center; gap: clamp(36px, 5vw, 80px); width: 100%; }
.welcome-copy { display: flex; flex-direction: column; align-items: flex-start; gap: 0; min-width: 0; }
.welcome-kicker { color: #c56337; font-size: 11px; line-height: 1.6; font-weight: 700; letter-spacing: .18em; text-transform: uppercase; margin-bottom: 23px; }
.intro-title { color: #28352c; font-size: clamp(36px, 4.1vw, 58px); line-height: 1.17; font-weight: 750; letter-spacing: -.045em; white-space: pre-line; }
.intro-subtitle { max-width: 420px; margin-top: 22px; color: #758070; font-size: 15px; line-height: 1.9; }
.welcome-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-top: 28px; }
.intro-import { min-height: 44px; padding: 0 22px; border-radius: 7px; font-size: 14px; font-weight: 650; }
.welcome-history { min-height: 44px; padding: 0 15px; font-size: 14px; border: 1px solid #d9dfd1; border-radius: 7px; }
.welcome-note { margin-top: 15px; color: #98a18f; font-size: 11px; line-height: 1.6; }
.welcome-visual { min-width: 0; width: 100%; padding: 24px 24px 18px; gap: 0; color: #fff; background: #263a31; border-radius: 12px; }
.court-board { width: 100%; overflow: hidden; padding: 24px 24px 18px; color: #fff; background: #263a31; border-radius: 12px; transform: rotate(-2deg); }
.court-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; color: #b4c4b2; font-size: 9px; line-height: 1.5; font-weight: 650; letter-spacing: .13em; }
.court-art-wrap { width: 100%; padding: 20px 0 16px; }
.court-art { display: block; width: 100%; height: auto; }
.court-art svg { display: block; width: 100%; height: auto; }
.court-caption { display: flex; align-items: center; justify-content: space-between; gap: 12px; color: #a3b69f; font-size: 11px; line-height: 1.6; padding-top: 5px; border-top: 1px solid #ffffff15; }
.court-caption strong { color: #f6f2e4; font-size: 12px; font-weight: 600; }
.court-caption-title { color: #f6f2e4; font-size: 12px; font-weight: 600; }
.welcome-workflow { display: grid !important; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 36px; width: min(1180px, 100%); margin-top: 62px; padding-top: 25px; border-top: 1px solid #dddfd3; }
.workflow-step { display: grid !important; grid-template-columns: 36px minmax(0, 1fr); gap: 4px 12px; align-items: start; min-width: 0; }
.workflow-step > .q-column { grid-column: 2; min-width: 0; }
.step-number { grid-column: 1; grid-row: 1 / 3; color: #b4bdab; font-size: 27px; line-height: 1.3; font-weight: 400; font-family: var(--font-mono); letter-spacing: -.08em; }
.step-title { grid-column: 2; color: #3c493d; font-size: 14px; line-height: 1.6; font-weight: 650; }
.step-copy { grid-column: 2; color: #929d88; font-size: 12px; line-height: 1.8; max-width: 270px; }

/* The video is the only dark canvas in the loaded workspace. */
.video-stage { position: relative; isolation: isolate; min-width: 0; min-height: 0; }
.review-focus.has-video .video-stage { background: #161d19; container-type: size; }
.video-stage > .video-preview {
  flex: 0 0 auto; width: min(100cqw, calc(100cqh * 1.777778)) !important;
  max-width: 100% !important; max-height: 100cqh !important;
  border: 0; border-radius: 0 !important;
}
.video-stage video { object-fit: contain; border-radius: 0; }
.frame-tools { background: #fff; }
.frame-tools .q-btn { font-size: 12px; }
.frame-tools .q-field { font-size: 12px; }
@media (min-width: 861px) {
  /* Keep the timeline useful while returning vertical room to the player. */
  .review-focus.has-video > .frame-tools { padding-top: 2px !important; padding-bottom: 2px !important; }
  .review-focus.has-video > .frame-tools .timeline-hint { display: none !important; }
  .review-focus.has-video > .frame-tools .q-btn { min-height: 28px; }
  .review-focus.has-video > .frame-tools .q-field { min-height: 30px; }
}
@media (min-width: 1000px) {
  /* Keep the dark player canvas close to the 16:9 preview instead of
     stretching it across a much wider, height-limited workspace. */
  .review-focus.has-video > .video-stage {
    align-self: center;
    width: min(100%, calc(177.7778vh - 728.9px));
  }
}

/* A readable queue: thumbnails first, labels second, details on demand. */
.clip-queue > .q-column, .clip-queue > .q-list { min-height: 0; }
.clip-queue .app-pane-head > .q-row:first-child > .q-column > div:first-child { font-size: 15px; }
.queue-progress { padding: 0; border: 0; background: transparent; }
.queue-progress .q-linear-progress { border-radius: 2px; overflow: hidden; }
.queue-filter { min-height: 31px; padding: 2px 8px; border: 1px solid transparent; border-radius: 6px !important; font-size: 12px !important; font-weight: 500; }
.queue-stats { padding-top: 5px; }
.queue-stats > * { color: var(--text-tertiary); font-size: 11px; }
.queue-scroll { padding: 9px 10px !important; }
.queue-scroll .empty-state { padding: 58px 22px; }
.clip-row { position: relative; min-width: 0; min-height: 76px; padding: 10px 9px; border: 1px solid transparent; border-radius: 7px; background: #fff; transition: background .12s ease; }
.clip-row:hover { background: #f7f8f3 !important; }
.clip-row.selected, .clip-row.active { background: #fff1e8 !important; border-color: #f1c6b0 !important; outline: none; }
.clip-row.selected::before, .clip-row.active::before { content: ''; position: absolute; inset: 12px auto 12px 0; z-index: 2; width: 3px; border-radius: 2px; background: var(--accent); }
.clip-row .row-hit { position: absolute; inset: 0; z-index: 0; cursor: pointer; border-radius: 7px; }
.clip-row .clip-meta, .clip-row .clip-thumb { position: relative; z-index: 1; }
.clip-row .row-actions, .clip-row .clip-row-actions { display: none !important; }
.clip-row .clip-thumb { flex: 0 0 88px !important; width: 88px !important; height: 53px !important; overflow: hidden; border: 0 !important; border-radius: 4px !important; background: #202a23 !important; margin-right: 5px; }
.clip-thumb img { width: 100%; height: 100%; object-fit: cover; }
.clip-meta { min-width: 0; flex: 1 1 auto; display: flex; flex-direction: column; justify-content: center; gap: 5px; }
.clip-heading { min-width: 0; color: var(--text-primary); font-size: 14px; line-height: 1.3; font-weight: 650; }
.clip-heading .q-badge { font-size: 10px; }
.clip-subline { min-width: 0; color: var(--text-secondary); font-size: 12px; line-height: 1.3; }
.clip-subline .q-btn { min-height: 22px !important; }
.clip-person { color: #88927f !important; background: transparent; border: 0 !important; }
.clip-play { position: absolute; inset: 0; display: grid; place-items: center; color: #fff; background: #0005; font-size: 16px; opacity: 0; transition: opacity .12s; pointer-events: none; }
.clip-row:hover .clip-play { opacity: 1; }

/* Compact, generous review strip instead of a dense inspector. */
.review-console > .app-pane-head { min-height: 39px; padding: 9px 18px 7px; background: #fff; border-bottom: 0; }
.review-body { flex: 1 1 auto; min-width: 0; min-height: 0; display: flex; flex-direction: row; align-items: center; gap: 16px; padding: 0 16px !important; overflow: auto; }
.review-summary { flex: 0 0 138px; min-width: 130px; display: flex; flex-direction: column; justify-content: center; gap: 4px; }
.review-fields { flex: 1 1 230px; min-width: 230px; display: flex; flex-direction: column; justify-content: center; gap: 7px; }
.review-time { color: #2e3a31; font-size: clamp(26px, 2.4vw, 34px); line-height: 1.15; font-weight: 650; letter-spacing: -.045em; }
.review-verdict { color: #8e9987; font-size: 12px; line-height: 1.5; }
.review-field-label { min-width: 62px; color: #8a9583; font-size: 12px; font-weight: 500; }
.review-body .q-btn { min-height: 32px; }
.review-body .q-btn__content { font-size: 13px; font-weight: 600; }
.review-body .q-field { font-size: 13px; }
.review-score .q-btn, .score-button { min-width: 48px; border: 1px solid transparent; border-radius: var(--radius); }
.review-save { color: #9aa390; font-size: var(--fs-sm); }
.review-save.save-ok { color: #4f8a67; }
.review-save.save-pending { color: #b58a3c; }
.review-save.save-error { color: #bb6552; }
.review-reject { min-width: 94px; border: 1px solid #e5c9be; border-radius: var(--radius); }
.evidence-panel { flex: 0 1 250px; min-width: 170px; max-height: 100%; overflow: auto; padding-left: 12px; border-left: 1px solid var(--border-subtle); }
.evidence-dialog { width: min(640px, 92vw); max-height: 82vh; overflow: auto; padding: 24px; color: var(--text-primary); background: #fff; border: 1px solid var(--border-subtle); border-radius: 12px; }
.evidence-content { max-height: 65vh; overflow: auto; }
.inspector-toggle { display: none !important; }

/* Supporting surfaces stay quiet but readable. */
.params-drawer { position: fixed; right: 0; top: 68px; bottom: 42px; z-index: 20; display: flex; flex-direction: column; width: 370px; max-width: 92vw; background: #fff; border-left: 1px solid #dfe4d8; box-shadow: -12px 0 32px #26392912; transform: translateX(102%); transition: transform .22s ease; }
.params-drawer.open { transform: translateX(0); }
.workspace-empty .params-drawer { bottom: 0; }
.cfg-group { margin-top: 10px; color: #728269; font-size: 12px; letter-spacing: .04em; font-weight: 600; }
.cfg-group::after { content: ''; display: block; height: 1px; margin-top: 8px; background: var(--border-subtle); }
.cfg-hint { color: #9aa38e; font-size: 11px; line-height: 1.7; }
.insp-card { padding: 12px 14px; background: #f7f8f3; border: 1px solid var(--border-subtle); border-radius: 7px; }
.meta-pill { padding: 3px 8px; color: var(--text-secondary); background: var(--bg-elevated); border: 1px solid var(--border-subtle); border-radius: 5px; font-size: 12px; }
.pending-pill { display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; color: #ab7854; background: #fff7ee; border: 1px solid #f1dfc7; border-radius: 6px; font-size: 11px; white-space: nowrap; }
.bar-track { width: 100%; height: 5px; overflow: hidden; background: #e7ebdf; border-radius: 3px; }
.bar-fill { display: block; height: 100%; border-radius: 3px; }
.kv-row { display: flex; justify-content: space-between; gap: 12px; padding: 6px 0; color: var(--text-secondary); border-bottom: 1px solid #e9ecdf; font-size: 12px; }
.kv-row:last-child { border-bottom: none; }
.kv-row b { color: var(--text-primary); font-weight: 600; font-variant-numeric: tabular-nums; }
.empty-state { display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px; padding: 32px 20px; color: #b3bba8; text-align: center; }
.empty-state .empty-title { color: #7c8972; font-size: 14px; font-weight: 600; }
.empty-state .empty-hint { max-width: 240px; color: #a1ac95; font-size: 12px; line-height: 1.8; }
.empty-state.error .empty-title { color: var(--err); }
.app-banner { display: none; align-items: center; gap: 8px; padding: 10px 18px; background: #fff2ed; border-bottom: 1px solid #ecd0c4; }
.app-banner.show { display: flex; }
.app-banner .banner-text { flex: 1; min-width: 0; color: #b86149; font-size: 12px; }
.app-banner .banner-close { color: #b86149; }
.history-row { border-color: #e2e7d9 !important; transition: background .15s ease; }
.history-row:hover, .result-card:hover { background: #f5f7ef !important; }
.history-row.selected { border-color: #e7a381 !important; background: #fff2e9 !important; }
.result-card { position: relative; border-left: 2px solid transparent !important; transition: background .15s ease; }
.result-card:hover { border-left-color: var(--accent) !important; }

@media (min-width: 1381px) {
  .app-workspace { grid-template-columns: minmax(0, 1fr) 370px; }
}
@media (min-width: 1000px) and (max-width: 1180px) {
  .app-workspace { grid-template-columns: minmax(0, 1fr) 330px; }
  .app-topbar { gap: 8px; padding: 0 16px; }
  .app-topbar .meta-pill, .file-sub { display: none; }
  .review-body { gap: 16px; }
  .review-summary { flex-basis: 145px; }
}
@media (min-width: 861px) and (max-width: 999px) {
  .app-workspace { grid-template-columns: minmax(0, 1fr) 305px; grid-template-rows: minmax(0, 1fr) auto; }
  .app-workspace > .review-console { width: calc(100% - 24px); height: auto; min-height: 230px; margin: 8px auto; }
  .app-topbar { gap: 7px; padding: 0 14px; }
  .app-topbar .meta-pill, .file-sub { display: none; }
  .studio-brand { margin-right: 0; }
  .file-info { padding-left: 12px; }
  .review-body { flex-wrap: wrap; align-content: center; gap: 8px; }
  .review-summary { flex: 0 1 140px; }
  .review-fields { flex: 1 1 230px; }
  .review-actions { gap: 6px; flex-wrap: wrap; }
  .welcome-hero { gap: 32px; }
  .welcome-visual { padding: 18px; }
  .court-board { padding: 18px; }
}
@media (max-width: 860px) {
  .app-shell { overflow-y: auto; overflow-x: hidden; }
  .app-topbar { flex-basis: 62px; min-height: 62px; gap: 7px; padding: 0 15px; }
  .studio-brand { margin-right: auto; }
  .app-topbar > .q-space, .app-topbar .file-info, .app-topbar .file-sub,
  .app-topbar .meta-pill, .app-topbar .pending-pill { display: none !important; }
  .app-topbar .q-btn { min-height: 34px; font-size: 12px; }
  .app-topbar :is(.history-action, .settings-action) { min-width: 34px; width: 34px; padding: 4px; }
  .app-topbar :is(.history-action, .settings-action) .q-btn__content { font-size: 0; gap: 0; }
  .app-topbar :is(.history-action, .settings-action) .q-icon { margin: 0; font-size: 20px; }
  .app-workspace { flex: 1 0 auto; grid-template-columns: minmax(0, 1fr); grid-template-rows: calc(56.25vw + 186px) auto minmax(340px, 58vh); grid-template-areas: 'focus' 'console' 'queue'; overflow: visible; }
  .app-workspace > .review-console { width: calc(100% - 24px); min-height: 230px; height: auto; margin: 8px auto; overflow: visible; }
  .app-workspace > .clip-queue { min-height: 300px; border-left: 0; border-top: 1px solid var(--border-subtle); }
  .app-pane-head { padding: 12px 15px 10px; }
  .review-body { flex: 0 0 auto; flex-wrap: wrap; align-content: flex-start; gap: 12px; padding: 10px 15px !important; overflow: visible; }
  .review-summary { flex: 1 1 160px; }
  .review-fields { flex: 1.4 1 240px; }
  .review-actions { flex-wrap: wrap; padding: 3px 15px 14px; }
  .evidence-panel { flex: 1 1 100%; min-width: 0; max-height: 240px; padding: 10px 0 0; border-left: 0; border-top: 1px solid var(--border-subtle); }
  .params-drawer { top: 0; bottom: 0; }
  .workspace-empty .app-workspace { flex: 1 1 auto; min-height: 0; overflow: auto; }
  .workspace-empty .review-focus { min-height: 0; height: auto; overflow: visible; }
  .workspace-empty .video-stage { min-height: 0; }
  .workspace-intro { min-height: 0; justify-content: flex-start; padding: 40px 28px 30px; }
  .welcome-layout { width: min(640px, 100%); }
  .welcome-hero { grid-template-columns: 1fr; gap: 32px; }
  .welcome-copy { align-items: flex-start; }
  .welcome-kicker { margin-bottom: 17px; }
  .intro-title { font-size: clamp(33px, 6.2vw, 48px); }
  .intro-subtitle { max-width: 480px; margin-top: 16px; font-size: 14px; }
  .welcome-actions { margin-top: 22px; }
  .welcome-visual { max-width: 580px; padding: 22px; }
  .court-board { transform: rotate(-1deg); }
  .court-art-wrap { padding: 16px 0 12px; }
  .welcome-workflow { width: min(640px, 100%); margin-top: 32px; gap: 20px; padding-top: 22px; }
  .workflow-step { grid-template-columns: 1fr; gap: 4px; }
  .workflow-step > .q-column { grid-column: 1; }
  .step-number { grid-column: 1; grid-row: 1; font-size: 22px; }
  .step-title, .step-copy { grid-column: 1; }
  .step-copy { font-size: 11px; }
}
@media (max-width: 480px) {
  .app-topbar { gap: 4px; padding: 0 10px; }
  .studio-brand { gap: 7px; }
  .studio-brand img { width: 28px; height: 28px; }
  .studio-title { font-size: 14px; }
  .workspace-eyebrow { font-size: 8px; letter-spacing: .08em; }
  .app-topbar .detect-action { padding: 5px 10px; }
  .app-topbar .import-action { width: 28px; min-width: 28px; }
  .review-summary, .review-fields { flex: 1 1 100%; min-width: 0; }
  .workspace-intro { padding: 30px 22px; }
  .intro-title { font-size: 34px; }
  .intro-subtitle { font-size: 13px; }
  .welcome-actions { gap: 9px; }
  .intro-import { padding: 0 17px; }
  .welcome-history { padding: 0 12px; }
  .court-board, .welcome-visual { padding: 16px 16px 13px; }
  .court-head { font-size: 7px; letter-spacing: .08em; }
  .court-caption { font-size: 9px; }
  .court-caption strong { font-size: 10px; }
  .welcome-workflow { grid-template-columns: 1fr; gap: 18px; }
  .workflow-step { grid-template-columns: 32px minmax(0, 1fr); gap: 3px 11px; }
  .workflow-step > .q-column { grid-column: 2; }
  .step-number { grid-column: 1; grid-row: 1 / 3; }
  .step-title, .step-copy { grid-column: 2; }
  .step-copy { max-width: none; }
}

/* Immersive review: the frame owns the viewport; controls float above it. */
.workspace-empty .queue-toggle { display: none !important; }
.workspace-loaded {
  /* 审核模式沿用浅色工作台变量（顶栏/页面底色/抽屉都是浅色），
     只有视频区与审核台保持深色——早期版本把整套变量改成深色，导致整页发黑 */
  --review-topbar-height: 62px; --review-footer-height: 0px;
  background: var(--bg-canvas); overflow: hidden;
}
.workspace-loaded .app-topbar {
  position: fixed !important; inset: 0 0 auto; z-index: 30; width: 100vw;
  height: var(--review-topbar-height); min-height: var(--review-topbar-height);
  flex: 0 0 var(--review-topbar-height); background: rgba(255, 255, 255, .94);
  border-color: var(--border-subtle); backdrop-filter: blur(16px);
}
.workspace-loaded .studio-title { color: #26332b; }
.workspace-loaded .workspace-eyebrow { color: #8a9588; }
.workspace-loaded .file-info { border-color: var(--border-subtle); }
.workspace-loaded .app-topbar .meta-pill { color: #929b8e; }
.workspace-loaded .app-topbar .pending-pill { color: #b75328; background: #fff0e7; border-color: #f0cdbc; }
.workspace-loaded .queue-toggle { min-width: 76px; padding-inline: 12px; color: #394e48 !important; border: 1px solid var(--border-strong); background: #fff !important; }
.workspace-loaded.queue-open .queue-toggle { color: #b75328 !important; border-color: #ecb79a; background: #fff0e7 !important; }
/* 底栏已并入审核台，页面不再有底栏 */
.workspace-loaded .app-workspace {
  position: fixed !important; inset: 0; z-index: 1; display: flex !important;
  /* .row 自带 flex-wrap: wrap，不显式 nowrap 会把审核台换行挤出视口 */
  flex-direction: column; flex-wrap: nowrap !important; align-items: stretch;
  width: 100vw; height: 100dvh; min-height: 0; overflow: hidden;
  background: var(--bg-canvas); padding-top: var(--review-topbar-height);
}
.workspace-loaded .app-workspace > .review-focus {
  position: relative; flex: 1 1 auto; width: 100%; min-height: 0;
  /* 视频两侧不再露黑边：画布与工作台同色，视频本体自己带黑底 */
  padding: 0 !important; overflow: hidden; background: var(--bg-canvas);
}
.workspace-loaded .app-workspace > .clip-queue { display: none !important; }
/* 审核台高度随内容自适应：不再用固定高度 + 计算视频让位，
   否则标题行/操作行一变多就会互相压住（重叠的根因） */
.workspace-loaded .app-workspace > .review-console {
  position: relative; z-index: 20; flex: 0 0 auto;
  width: min(1220px, calc(100vw - 48px));
  height: auto; min-height: 0; margin: 6px auto 10px; padding: 7px 16px;
  display: grid; grid-template-columns: minmax(126px, 1fr) auto 1fr;
  grid-template-rows: auto auto;
  grid-template-areas: 'head head head' 'summary actions fields';
  align-items: center; gap: 4px 14px; overflow: visible; border: 1px solid var(--border-subtle);
  border-radius: 15px; background: #fff;
  box-shadow: 0 14px 40px #2639291f, 0 2px 6px #2639290f;
}
.workspace-loaded .review-console > .app-pane-head {
  grid-area: head; min-height: 26px; padding: 0; background: transparent; border: 0;
  flex-wrap: nowrap; gap: 10px;
}
.workspace-loaded .review-status { flex: 1 1 auto; min-width: 0; font-size: var(--fs-xs); color: #6b746c; }
.workspace-loaded .review-mini-bar { height: 4px; }
.workspace-loaded .review-console > .review-body { display: contents !important; }
.workspace-loaded .review-summary { grid-area: summary; flex: none; min-width: 0; gap: 1px; }
.workspace-loaded .review-fields { grid-area: fields; flex: none; min-width: 0; gap: var(--gap-xs); }
.workspace-loaded .review-time { color: var(--text-primary); }
.workspace-loaded .review-verdict, .workspace-loaded .review-field-label { color: #8a9583; }
.workspace-loaded .review-actions { grid-area: actions; display: flex; flex-direction: column; align-items: stretch; justify-content: center; gap: var(--gap-xs); padding: 0; }
.workspace-loaded .review-actions-main { display: flex; align-items: center; justify-content: center; flex-wrap: nowrap; gap: var(--gap-xs); }
/* 尺寸（高度/字号/圆角）只在下方「审核台唯一排版入口」里定义，
   这里不再写第二遍——旧实现这里一套、下面又一套，靠书写顺序取胜。 */
.workspace-loaded .review-focus.has-video > .video-stage {
  /* 审核台改为流式排在视频下方后，视频区回到「填满剩余空间」，
     容器查询高度由 flex 布局确定，不再做高度计算 */
  position: absolute; inset: 0;
  z-index: 0; display: flex !important; align-items: center;
  justify-content: center; width: 100% !important; height: 100%; min-height: 0;
  padding: 0 !important; overflow: hidden; background: transparent; container-type: size;
}
.workspace-loaded .review-focus.has-video > .video-stage > .video-preview {
  flex: 0 0 auto; width: min(100cqw, calc(100cqh * 1.777778)) !important;
  height: min(100cqh, calc(100cqw * .5625)) !important;
  max-width: 100cqw !important; max-height: 100cqh !important; margin: 0;
  aspect-ratio: 16 / 9; border: 0; border-radius: 10px !important; object-fit: contain;
  background: #000; box-shadow: 0 14px 36px #2639292e;
}
.workspace-loaded .review-focus.has-video > .frame-operations { display: none !important; }
/* 审核模式下帧选择器为空（仅标定篮筐时需要）：整条隐藏，避免悬浮条压住视频原生进度条 */
.workspace-loaded .review-focus.has-video > .frame-tools:not(.frame-operations):not(.calibrating) { display: none !important; }
.workspace-loaded .review-focus.has-video > .frame-tools:not(.frame-operations) {
  position: absolute; z-index: 16; left: 50%; bottom: 12px;
  transform: translateX(-50%); width: min(960px, calc(100vw - 40px)); flex: none;
  padding: 6px 14px 2px !important; border: 1px solid #46534a; border-radius: 12px;
  background: rgba(18, 25, 20, .78); backdrop-filter: blur(14px); box-shadow: 0 8px 28px #0006;
}
.workspace-loaded .review-focus.has-video > .frame-tools:not(.frame-operations) .timeline-hint { display: none !important; }
.workspace-loaded .app-banner.show { position: fixed; inset: var(--review-topbar-height) 0 auto; z-index: 32; width: 100vw; }
.workspace-loaded .params-drawer { top: var(--review-topbar-height); bottom: var(--review-footer-height); z-index: 35; }
.workspace-loaded .app-workspace > .clip-queue { background: #fff; }
.workspace-loaded .clip-queue .app-pane-head { background: #fff; border-color: var(--border-subtle); }
.workspace-loaded .queue-scroll { background: var(--bg-canvas); }
.workspace-loaded .clip-row { color: var(--text-primary); background: #fff; border-color: var(--border-subtle); }
.workspace-loaded .clip-row:hover { background: #f7f8f4 !important; }
.workspace-loaded .clip-row.selected, .workspace-loaded .clip-row.active { background: #fff0e7 !important; border-color: #ecb79a !important; }
.workspace-loaded .clip-heading { color: var(--text-primary); }
.workspace-loaded .clip-subline { color: var(--text-secondary); }
.workspace-loaded :is(.queue-close, .params-close) { color: var(--text-secondary) !important; }
.workspace-loaded .q-field--outlined .q-field__control:before { border-color: #d9ded4 !important; }
.workspace-loaded .q-field__native, .workspace-loaded .q-field__input { color: var(--text-primary) !important; }
.workspace-loaded .q-linear-progress__track { background: #dfe4da !important; }
.workspace-loaded.queue-open .app-workspace > .clip-queue {
  position: fixed; z-index: 25; inset: var(--review-topbar-height) 0 var(--review-footer-height) auto;
  display: flex !important; width: min(390px, calc(100vw - 28px)); height: auto;
  border-left: 1px solid var(--border-subtle); box-shadow: -24px 0 64px #0002;
}
/* ===== 审核台：唯一排版入口（P0 合并 · P1 尺寸阶梯）=====
   历史上有「基础版 / workspace-loaded 覆盖版 / 紧凑版」三层逐层覆盖，
   同一选择器最多写过 16 次，改一条会被后面的同名声明悄悄盖掉。
   现在尺寸只在这里定义，且一律引用令牌：
     主操作（上一条 / 下一条 / 误报 / 得分）= --ctl-h (28)
     次要操作（集锦 / 补录 / 字段行）      = --ctl-h-sm (24)
     页头微件（取消 / 宫格）              = --ctl-h-xs (22)
   新增控件请复用上面档位，不要写裸数值。 */
.workspace-loaded .app-workspace > .review-console {
  padding: 6px 14px; grid-template-columns: minmax(126px, 1fr) auto 1fr;
  gap: 2px 12px;
}
.workspace-loaded .review-console > .app-pane-head { min-height: 20px; gap: 8px; }
.workspace-loaded .review-console > .app-pane-head > .q-label:first-child {
  font-size: var(--fs-sm); font-weight: 600; letter-spacing: .14em; text-transform: uppercase;
}
.workspace-loaded .review-console > .app-pane-head .q-btn {
  min-height: var(--ctl-h-xs); font-size: var(--fs-sm); padding: 0 7px;
  border: 1px solid var(--border-subtle);
}
.workspace-loaded .review-status { font-size: var(--fs-xs); }
.workspace-loaded .review-cancel {
  font-size: var(--fs-sm); min-height: var(--ctl-h-xs); padding: 0 8px;
  border: 1px solid var(--border-subtle);
}
.workspace-loaded .review-mini-bar { height: 3px; max-width: 64px; }

.workspace-loaded .review-summary {
  align-self: stretch; flex-direction: row; align-items: center; justify-content: center;
  gap: 12px; padding-right: 10px; border-right: 1px solid var(--border-subtle);
  flex-wrap: nowrap;
}
/* 左侧板块右侧的 2×2 宫格：原始预览 / 结果片段 + 补跑 AI / AI 详情 */
.workspace-loaded .review-quick-grid {
  margin-left: auto; flex: 0 0 auto;
  display: grid; grid-template-columns: repeat(2, minmax(88px, 1fr)); gap: var(--gap-xs);
  width: min(216px, 100%);
}
.workspace-loaded .review-quick-grid .q-btn {
  width: 100%; min-height: var(--ctl-h-xs) !important; padding: 0 7px !important;
  font-size: var(--fs-sm) !important; border-radius: var(--radius-sm);
  border: 1px solid var(--border-subtle);
}
.workspace-loaded .review-quick-grid .q-btn .q-icon { font-size: 13px; }
.workspace-loaded .review-save { font-size: var(--fs-xs); }
.workspace-loaded .review-summary .workspace-eyebrow {
  font-size: var(--fs-sm); font-weight: 600; letter-spacing: .12em;
}
.workspace-loaded .review-time { font-size: 17px; font-weight: 700; line-height: 1.15; letter-spacing: .01em; }
.workspace-loaded .review-verdict { font-size: var(--fs-sm); line-height: 1.3; font-weight: 600; color: #6b746c; }
/* 判定行：进球绿、误报红（含 ✓ / × 符号本身），AI 建议用琥珀色 */
.workspace-loaded .review-verdict.verdict-keep { color: #2f7a52; background: #edf6f0; padding: 0 6px; border-radius: var(--radius-sm); }
.workspace-loaded .review-verdict.verdict-reject { color: #b5483e; background: #fdf1ef; padding: 0 6px; border-radius: var(--radius-sm); }
.workspace-loaded .review-verdict.verdict-ai { color: #a9782f; font-weight: 600; }

/* --- 右：字段行（集锦 / 补录）---
   同一套栅格：标签列定宽 40px、内容左对齐、gap 一致，两行起始边严格对齐 */
.workspace-loaded .review-fields { gap: var(--gap-xs); padding: 0 0 0 10px; }
.workspace-loaded .review-field-label { min-width: 52px; font-size: var(--fs-sm); }
.workspace-loaded .review-fields .q-btn {
  min-height: var(--ctl-h-sm); font-size: var(--fs-sm); padding: 0 8px; border-radius: var(--radius);
}
.workspace-loaded .review-fields .q-btn__content { font-size: var(--fs-sm); }
.workspace-loaded .review-export,
.workspace-loaded .review-insert {
  display: flex; align-items: center; justify-content: flex-start;
  gap: var(--gap); min-width: 0;
}
.workspace-loaded .review-export .review-field-label,
.workspace-loaded .review-insert .review-field-label {
  flex: 0 0 40px; min-width: 0; width: 40px; margin: 0;
  font-size: var(--fs-sm); text-align: left;
}
.workspace-loaded .review-insert-input {
  /* 与集锦行的人物下拉同宽（118px）：两行控件列宽一致，输入框不撑满整行 */
  flex: 0 0 118px; width: 118px; min-width: 0; max-width: 118px; margin: 0;
}
.workspace-loaded .review-export .q-field { flex: 0 1 118px; min-width: 96px; margin: 0; }
.workspace-loaded .review-export .q-field,
.workspace-loaded .review-export .q-field__control { height: var(--ctl-h-sm); min-height: var(--ctl-h-sm); }
.workspace-loaded .review-export .q-field__marginal { height: var(--ctl-h-sm); }
.workspace-loaded .review-export .q-field__native { min-height: 0; padding: 0; font-size: var(--fs-sm); }
.workspace-loaded .review-export .q-btn {
  min-height: var(--ctl-h-sm); font-size: var(--fs-sm); padding: 0 8px; border-radius: var(--radius);
  border: 1px solid var(--border-subtle);
}
/* 主操作（每行唯一）：实心橙底、无边框、唯一 700 字重 */
.workspace-loaded .review-export .q-btn.export-action {
  border-color: var(--accent); font-weight: 700;
}
.workspace-loaded .review-export .q-btn.export-action .q-btn__content { font-weight: 700; }
.workspace-loaded .review-insert .q-field__control { min-height: var(--ctl-h-sm) !important; height: var(--ctl-h-sm); }
.workspace-loaded .review-insert .q-field__marginal { height: var(--ctl-h-sm); }
.workspace-loaded .review-insert .q-field__native { padding: 0; font-size: var(--fs-sm); }
.workspace-loaded .review-insert .q-btn {
  min-height: var(--ctl-h-sm); font-size: var(--fs-sm); padding: 0 8px; border-radius: var(--radius);
  border: 1px solid var(--border-subtle);
}

/* --- 中：导航 / 误报 / 本球得分 --- */
.workspace-loaded .review-actions {
  gap: var(--gap-xs); padding: 0 10px; border-right: 1px solid var(--border-subtle);
  align-items: center;
}
.workspace-loaded .review-actions-main { gap: var(--gap); }
/* 导航宫格：上一条/下一条在上，误报整行在下（「✓ 进球」与得分重复，已移除） */
.workspace-loaded .review-grid-nav {
  display: grid; grid-template-columns: repeat(2, minmax(84px, 1fr));
  gap: var(--gap-xs); flex: 0 0 auto;
}
.workspace-loaded .review-grid-nav .q-btn { width: 100%; min-width: 0; }
.workspace-loaded .review-grid-nav .q-btn__content { justify-content: center; }
/* 次级操作统一「1px 边框 + 透明底」；× 误报属状态类，保留自己的浅红底+边框 */
.workspace-loaded .review-grid-nav .q-btn:not(.review-reject) {
  border: 1px solid var(--border-subtle);
}
.workspace-loaded .review-grid-nav .review-reject { grid-column: 1 / -1; }
.workspace-loaded .review-score { justify-content: center; gap: var(--gap); }
.workspace-loaded .review-score .review-field-label { min-width: 0; font-size: var(--fs-sm); }
/* 主操作统一高度/字号：上一条、下一条、误报、1/2/3 分、未记分 */
.workspace-loaded .review-actions-main .q-btn,
.workspace-loaded .review-score .q-btn {
  min-height: var(--ctl-h); font-size: var(--fs-sm); padding: 0 8px;
  border-radius: var(--radius);
}
.workspace-loaded .review-actions-main .q-btn__content { font-size: var(--fs-sm); }
/* 「未记分」是次级操作（透明底+边框），无边框纯文字按钮不再混排 */
.workspace-loaded .review-score .score-clear { border: 1px solid var(--border-subtle); }

/* ===== 标定（拖拽框选）=====
   入口浮在画面左上角，只在「已加载视频且还没标定」时出现；进入标定模式后
   光标变十字，未进入时点画面不会产生任何标定点（误触防护）。 */
/* 标定入口已挪到顶栏正中（绝对定位居中，不参与顶栏 flex 排布） */
.app-topbar { position: relative; }
.calib-dock {
  position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); z-index: 6;
  display: flex; align-items: center; gap: 8px;
  padding: 3px 10px 3px 4px; border-radius: 999px;
  background: rgba(255, 255, 255, .94); border: 1px solid var(--border-subtle);
  box-shadow: 0 2px 10px #26392914;
}
.calib-dock .q-btn { min-height: 22px; font-size: 11.5px; color: #3f4a42 !important; }
.calib-dock .q-btn .q-icon { font-size: 15px; }
.calib-dock-hint { font-size: 10.5px; line-height: 1.3; color: var(--text-secondary); }
.calib-mode .video-preview { cursor: crosshair; }
.calib-mode .video-preview img { user-select: none; -webkit-user-drag: none; }

@layer quasar_importants {
  .workspace-loaded .q-btn.score-idle { color: #59635a !important; background: #f3f5f0 !important; border-color: #dfe4da !important; }
  .workspace-loaded .q-btn.score-selected { color: var(--accent) !important; background: #fff0e7 !important; border-color: #ecb79a !important; }
  .workspace-loaded .q-btn.review-reject { color: #a3594d !important; background: #fff9f6 !important; border-color: #e5c9be !important; }
  .workspace-loaded .q-btn.queue-filter.filter-active { color: #b75328 !important; background: #fff0e7 !important; }
  .workspace-loaded .q-btn.queue-toggle { color: #394e48 !important; background: #fff !important; }
  .workspace-loaded.queue-open .q-btn.queue-toggle { color: #b75328 !important; background: #fff0e7 !important; }
  .workspace-loaded .q-btn:is(:disabled, .disabled, [aria-disabled='true']) { color: #a8aea4 !important; background: #f0f1eb !important; border-color: #e4e7df !important; }
}
@media (max-width: 1100px) {
  .workspace-loaded .app-workspace > .review-console {
    width: calc(100vw - 24px);
    display: flex; flex-direction: column; align-items: stretch; gap: 4px; padding: 7px 0 6px;
  }
  .workspace-loaded .review-console > .app-pane-head { min-height: 26px; padding: 0 12px; flex-wrap: wrap; }
  .workspace-loaded .review-console > .review-body { display: flex !important; flex: 0 0 auto; flex-wrap: wrap; align-content: center; gap: 3px 12px; padding: 2px 12px !important; }
  .workspace-loaded .review-summary { flex: 0 0 138px; min-width: 128px; }
  .workspace-loaded .review-fields { flex: 1 1 230px; min-width: 220px; }
  .workspace-loaded .review-actions { flex: 0 0 auto; justify-content: flex-start; align-items: stretch; gap: 4px; padding: 0 10px; border-right: 0; }
  .workspace-loaded .review-actions .q-btn { min-height: 30px; }
  .workspace-loaded .review-export { flex-wrap: wrap; padding: 0 12px; }
  .workspace-loaded .review-insert { flex-wrap: wrap; padding: 0 12px; }
  /* 窄屏改为纵向堆叠：去掉为三列排版加的竖向分隔线 */
  .workspace-loaded .review-summary, .workspace-loaded .review-fields { border-right: 0; padding: 0 0 0 12px; }
  .workspace-loaded.queue-open .app-workspace > .clip-queue {
    inset: auto 0 0; width: 100%; height: min(74vh, 620px);
    border-top: 1px solid #37453a; border-left: 0; box-shadow: 0 -24px 64px #0009;
  }
  .workspace-loaded .app-topbar :is(.history-action, .settings-action, .queue-toggle) { min-width: 34px; width: 34px; padding: 4px; }
  .workspace-loaded .app-topbar :is(.history-action, .settings-action, .queue-toggle) .q-btn__content { font-size: 0; gap: 0; }
  .workspace-loaded .app-topbar :is(.history-action, .settings-action, .queue-toggle) .q-icon { margin: 0; font-size: 20px; }
}
@media (max-width: 860px) {
  .workspace-loaded .app-topbar { gap: 7px; padding-inline: 14px; }
  .workspace-loaded .app-topbar .meta-pill, .workspace-loaded .app-topbar .file-sub { display: none; }
  .workspace-loaded .review-console > .review-body { padding: 3px 12px !important; overflow: auto; }
  .workspace-loaded .review-actions { flex-wrap: wrap; padding: 0 10px 2px; }
  .workspace-loaded .params-drawer { top: 0; }
}
@media (max-width: 480px) {
  .workspace-loaded .app-topbar { gap: 4px; padding-inline: 10px; }
  .workspace-loaded .app-workspace > .review-console { width: calc(100vw - 16px); padding-bottom: 4px; }
  .workspace-loaded .review-console > .review-body { gap: 4px; padding-inline: 10px !important; }
  .workspace-loaded .review-summary, .workspace-loaded .review-fields { flex: 1 1 100%; min-width: 0; }
  .workspace-loaded .review-summary { flex-direction: row; flex-wrap: wrap; align-items: baseline; column-gap: 8px; }
  .workspace-loaded .review-actions { gap: 3px; }
  .workspace-loaded .review-actions .q-btn { min-height: 29px; padding-inline: 7px; font-size: 11px; }
  .workspace-loaded .review-focus.has-video > .frame-tools:not(.frame-operations) { width: calc(100vw - 16px); }
  .workspace-loaded .queue-toggle { min-width: 34px; width: 34px; padding: 4px; }
  .workspace-loaded .queue-toggle .q-btn__content { font-size: 0; gap: 0; }
  .workspace-loaded .queue-toggle .q-icon { margin: 0; font-size: 20px; }
}
@media (max-width: 860px) and (max-aspect-ratio: 4/3) {
  .workspace-loaded .review-focus.has-video > .video-stage {
    align-items: flex-start; justify-content: flex-start !important;
    padding-top: calc(var(--review-topbar-height) + 10px) !important;
  }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .01ms !important; transition-duration: .01ms !important; }
}
</style>
'''
