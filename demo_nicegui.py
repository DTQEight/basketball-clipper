"""篮球进球检测与自动剪辑交互式 Demo（NiceGUI）。

功能：
  1. 输入视频文件路径 → 加载
  2. 滑动到含篮筐的帧，点「框选篮筐」后在画面上拖出篮筐 + 篮网的范围（标定）
  3. 设置起止帧、置信度、最小进球间隔
  4. 点击「开始检测」→ diff + YOLO 双确认检测进球
  5. 每个进球生成独立预览片段，人工确认保留/删除
  6. 生成集锦视频（GPU 硬编加速）
  7. 历史记录支持加载后直接剪辑（无需重新检测）

架构：
  - services/state.py     全局状态 + 历史记录 + 片段缓存
  - services/video_utils.py 视频工具函数
  - services/detection.py  检测/剪辑/批量业务逻辑
  - demo_nicegui.py        UI 层（本文件）

用法:
    python demo_nicegui.py
浏览器打开 http://127.0.0.1:7871
"""
import os
import re
import sys
import time
import asyncio
import json
from pathlib import Path

def _get_bundle_root() -> Path:
    """代码/资源根目录：开发模式为项目根，冻结模式为 _MEIPASS。"""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).parent.resolve()


ROOT = _get_bundle_root()
sys.path.insert(0, str(ROOT))

import numpy as np
from fastapi import Request
from nicegui import ui, app

from services import state, detection, video_utils, goal_verifier, thumbnails, review_flow
from ui import theme

# 主按钮启动时刻（模块级，跨页面连接/刷新共享）：
# 用于 1s 双击去抖——启动后 1s 内再次点击"开始识别/批量识别"是双击误触，
# 忽略而不视为取消（加载/预热期的取消无 checkpoint 兜底且 auto 预热断点
# 会被判无效重来，双击等于白跑；任务运行中 >1s 的点击仍是正常取消）。
_START_STAMP = {"detect": 0.0, "batch": 0.0}

# "取消已请求"标记（模块级，跨页面连接/刷新共享）：
# 点「取消」后按钮会显示"正在取消..."并 disable，但此刻任务只是收到取消请求、
# 进度槽仍非空 → 页面 timer 的每 0.4s 同步会把按钮复位回"取消"+enable，防重复
# 点击的视觉反馈被打断。用本标记把"已请求取消"与"任务运行中"区分开：
# 标记为真时 timer 只维持"正在取消..."+禁用，直到任务真正结束（进度槽清空）。
_CANCEL_REQ = {"detect": False, "batch": False}

# 单球「导出」并发小锁（模块级，跨页面连接/刷新共享）：
# 旧实现是页面函数里的局部 dict —— NiceGUI 每次连接/刷新都独立执行页面函数，
# 各标签页各持一把锁，多标签可同时导出；进程级 NVENC 信号量虽会兜底排队不失败，
# 但并发导出会挤占预览片段/集锦的编码配额（驱动只允许 2 路会话），排队时间明显变长。
_EXPORT_CLIP_BUSY = {"on": False}

# 标定拖拽落点：前端算好图像坐标后 POST 上来，页面定时器取走成框。
# 走 HTTP 而不是 interactive_image 的 on_mouse，是因为后者的坐标来自事件
# offsetX，在缩放/letterbox 场景下不保证等于原图坐标；前端用 naturalWidth
# 换算更可靠，也顺手把「拖动中的虚线框」留在纯前端（不刷帧、不卡）。
_CALIB_RECT = {"rect": None}


@app.post('/api/calib_rect')
async def _api_calib_rect(request: Request):
    try:
        data = await request.json()
        _CALIB_RECT["rect"] = (int(data["x1"]), int(data["y1"]),
                               int(data["x2"]), int(data["y2"]))
    except Exception:
        return {"ok": False}
    return {"ok": True}

# 启动时从磁盘恢复片段缓存
state.init_clip_cache()
# 存量人物名单回填：全局名单上线前的旧分类（仅写在各视频 labels.persons）
# 一次性补收进 persons.json（幂等），使旧场次建的人物在新场次可选
state.harvest_persons_from_history()


# ============ 人物分类配色 ============
# 人物徽章/快捷选择/统计行统一从该调色板取色（暗色主题高可读）。
# 分配策略：按人物名排序循环取色 —— 同屏人物（通常 2-6 个）不撞色；
# 新增人物可能使整体色相偏移，但保证任何时刻同屏颜色唯一。
_PERSON_PALETTE = [
    ('#22d3ee', 'rgba(34, 211, 238, 0.14)'),   # cyan（与全局 accent 同色，排第一）
    ('#a78bfa', 'rgba(167, 139, 250, 0.14)'),  # violet
    ('#f472b6', 'rgba(244, 114, 182, 0.14)'),  # pink
    ('#fbbf24', 'rgba(251, 191, 36, 0.14)'),   # amber
    ('#4ade80', 'rgba(74, 222, 128, 0.14)'),   # green
    ('#fb923c', 'rgba(251, 146, 60, 0.14)'),   # orange
    ('#38bdf8', 'rgba(56, 189, 248, 0.14)'),   # sky
    ('#e879f9', 'rgba(232, 121, 249, 0.14)'),  # fuchsia
]


def _person_color_map(clips):
    """从 clips 列表构建 {人物名: (文字色, 背景色)} 映射（按名字排序循环取色）。"""
    names = sorted({c.get("person") for c in (clips or []) if c.get("person")})
    return {n: _PERSON_PALETTE[i % len(_PERSON_PALETTE)]
            for i, n in enumerate(names)}


# ============ 片段缩略图（磁盘缓存）============
# 实现在 services/thumbnails.py：检测切片阶段顺手生成（P1-4），UI 只读缓存。
# 这里保留别名，避免页面代码大量改名。
_BLANK_IMG = thumbnails.BLANK_IMG
_thumb_uri = thumbnails.uri
_thumb_for = thumbnails.ensure


# ============ YOLO/CUDA 启动自检 ============

YOLO_SELFCHECK = {"ok": False, "msg": ""}


def _yolo_selfcheck():
    """服务启动时在主线程做一次真实 YOLO 推理自检。

    作用：
      1. 提前在主线程创建 CUDA 上下文（后台线程首次创建可能触发驱动层崩溃）
      2. 驱动升级/环境损坏导致推理失败时，启动即可发现并在页面横幅提示，
         避免跑完整个视频（几十分钟）才发现 GPU 推理一直失败
    策略：不做 CPU 降级 —— CUDA 不可用或推理失败均判为失败（红色横幅），
    检测入口也会拒绝在 CPU 上运行（见 services/detection.py run_detect）。
    结果写入 YOLO_SELFCHECK（页面横幅读取）和 cache/warmup_status.log。
    """
    try:
        import torch
        from app import get_ball_model, get_device
        device = get_device()
        if device == "cpu":
            YOLO_SELFCHECK.update(ok=False,
                                  msg="CUDA 不可用（本服务需要 GPU 推理，不支持 CPU 降级）")
            _msg = "WARMUP-FAIL: CUDA not available, CPU fallback disabled"
        else:
            model, _weights = get_ball_model()
            warm = np.zeros((640, 640, 3), dtype=np.uint8)
            model.predict(warm, conf=0.5, imgsz=640, device=device, verbose=False)
            torch.cuda.empty_cache()
            YOLO_SELFCHECK.update(ok=True, msg=f"YOLO 自检通过（{device}）")
            _msg = f"WARMUP-OK: {device} context created on main thread"
    except Exception as e:
        import traceback
        YOLO_SELFCHECK.update(ok=False, msg=f"YOLO 自检失败：{e}")
        _msg = f"WARMUP-FAIL: {e}\n{traceback.format_exc()}"
    try:
        os.makedirs(state.CACHE_ROOT, exist_ok=True)
        with open(os.path.join(state.CACHE_ROOT, "warmup_status.log"), "w", encoding="utf-8") as f:
            f.write(_msg)
    except Exception:
        pass
    print(_msg, flush=True)  # 自检在 setup_logging 之前执行，直接 print（start 脚本会 tee）


_yolo_selfcheck()


# ============ NiceGUI 界面 ============

# 品牌资产静态目录（顶栏图标 / favicon）
app.add_static_files('/assets', str(ROOT / 'assets'))
# 进程退出兜底（P0-2）：服务正常关闭时让检测线程先把断点写盘
app.on_shutdown(lambda: state.flush_all("app-shutdown"))

@ui.page('/')
def main_page():
    ui.dark_mode().disable()
    ui.colors(primary='#e56b36', secondary='#637b73', accent='#e56b36',
              positive='#3f805d', negative='#b5483e', info='#537e85',
              warning='#a9782f', dark='#232523', dark_page='#f5f3ee')
    # 主题 / 布局 / 响应式样式统一在 ui/theme.py（P0-1 拆分 + P1-7 本地字体）
    ui.add_head_html(theme.HEAD_HTML)
    # 标定拖拽的橡皮筋矩形：纯前端绘制（只有松手后的成框走服务端），
    # 否则每次 mousemove 都要读帧+编码回传，手感会碎成幻灯片。
    ui.add_body_html('''
<script>
(function () {
  if (window.__bballCalibBand) return;
  window.__bballCalibBand = true;
  var band = null, start = null;
  function imgAt(target) {
    var host = target && target.closest ? target.closest('.video-preview') : null;
    if (!host) return null;
    return host.tagName === 'IMG' ? host : host.querySelector('img');
  }
  function inCalib() { return !!document.querySelector('.app-shell.calib-mode'); }
  function clear() {
    if (band) { band.remove(); band = null; }
    start = null;
  }
  document.addEventListener('pointerdown', function (ev) {
    if (ev.button !== 0 || !inCalib()) return;
    var img = imgAt(ev.target);
    if (!img) return;
    var r = img.getBoundingClientRect();
    if (!r.width || !r.height) return;
    start = {x: ev.clientX, y: ev.clientY};
    band = document.createElement('div');
    band.style.cssText = 'position:fixed;border:2px dashed var(--accent);' +
      'background:var(--accent-weak);border-radius:2px;pointer-events:none;' +
      'z-index:2147483000;display:none';
    document.body.appendChild(band);
    ev.preventDefault();
  }, true);
  document.addEventListener('pointermove', function (ev) {
    if (!band || !start) return;
    var x1 = Math.min(ev.clientX, start.x), y1 = Math.min(ev.clientY, start.y);
    var x2 = Math.max(ev.clientX, start.x), y2 = Math.max(ev.clientY, start.y);
    band.style.display = 'block';
    band.style.left = x1 + 'px';
    band.style.top = y1 + 'px';
    band.style.width = (x2 - x1) + 'px';
    band.style.height = (y2 - y1) + 'px';
  }, true);
  function toImage(img, cx, cy) {
    var r = img.getBoundingClientRect();
    var nw = img.naturalWidth || r.width, nh = img.naturalHeight || r.height;
    // object-fit: contain —— 先还原真实内容区，避免留白被算进缩放比
    var boxAspect = r.width / r.height, imgAspect = nw / nh, cw, ch;
    if (imgAspect > boxAspect) { cw = r.width; ch = r.width / imgAspect; }
    else { ch = r.height; cw = r.height * imgAspect; }
    var ox = r.left + (r.width - cw) / 2, oy = r.top + (r.height - ch) / 2;
    return {
      x: Math.max(0, Math.min(nw, Math.round((cx - ox) / cw * nw))),
      y: Math.max(0, Math.min(nh, Math.round((cy - oy) / ch * nh)))
    };
  }
  document.addEventListener('pointerup', function (ev) {
    if (!band || !start) { clear(); return; }
    var img = imgAt(ev.target) || document.querySelector('.video-preview img');
    var dx = Math.abs(ev.clientX - start.x), dy = Math.abs(ev.clientY - start.y);
    var sx = start.x, sy = start.y;
    clear();
    if (!img || dx < 6 || dy < 6) return;   // 单击 / 手抖：不提交
    var a = toImage(img, sx, sy), b = toImage(img, ev.clientX, ev.clientY);
    fetch('/api/calib_rect', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        x1: Math.min(a.x, b.x), y1: Math.min(a.y, b.y),
        x2: Math.max(a.x, b.x), y2: Math.max(a.y, b.y)
      })
    }).catch(function () {});
  }, true);
  window.addEventListener('blur', clear);
})();
</script>
''')
    # 侧滑面板点「旁边」自动收起：设置抽屉（.params-drawer.open）与片段队列
    # （.app-shell.queue-open）都是 fixed 覆盖层；点击面板外（且不在浮层菜单/对话框里、
    # 不是对应的开启按钮）时，代为点击各自的关闭按钮 —— 走正常事件链，状态仍归服务端。
    ui.add_body_html('''
<script>
(function () {
  if (window.__bballSideDismiss) return;
  window.__bballSideDismiss = true;
  document.addEventListener('pointerdown', function (ev) {
    var t = ev.target;
    if (!t || !t.closest) return;
    // 下拉菜单 / 对话框 / 通知 / 提示是挂在 body 下的浮层，点它们不算点「旁边」
    if (t.closest('.q-menu, .q-dialog, .q-notifications, .q-tooltip, .q-drawer')) return;
    var drawer = document.querySelector('.params-drawer.open');
    if (drawer && !t.closest('.params-drawer')
        && !t.closest('.settings-action, .import-action')) {
      var pb = drawer.querySelector('.params-close');
      if (pb) { pb.click(); return; }
    }
    var shell = document.querySelector('.app-shell');
    if (!shell || !shell.classList.contains('queue-open')) return;
    if (!t.closest('.clip-queue') && !t.closest('.queue-toggle')) {
      var qb = document.querySelector('.queue-close');
      if (qb) qb.click();
    }
  }, true);
})();
</script>
''')
    # 结果播放器「换源后等就绪再 play」：
    # NiceGUI 的 ui.video 把代码里的 prop `src` 经 video.js 的 computed_src 在 Vue
    # updated 钩子里才真正写到 <video> 上；set_source() 紧接着 run_method('play')
    # 会打到旧/空的 src 上（play() 被拒且无提示）→ 首个片段黑屏/不播，必须切到第二段
    # 再切回第一段才恢复。这里由前端等 currentSrc 指到新路由且 readyState>=2 再 play。
    ui.add_body_html('''
<script>
(function () {
  if (window.__bbPlayResultVideo) return;
  window.__bbPlayResultVideo = function (want) {
    var el = document.querySelector('video.result-video-el');
    if (!el) return;
    // 连点多条时旧轮询作废，避免旧请求超时后把用户后来手动暂停的视频又 play 起来
    var seq = (window.__bbPlayResultSeq || 0) + 1;
    window.__bbPlayResultSeq = seq;
    var done = false;
    function attempt() {
      if (done || window.__bbPlayResultSeq !== seq) return;
      done = true;
      try {
        var p = el.play();
        if (p && p.catch) p.catch(function () {});
      } catch (e) {}
    }
    function ready() {
      var cur = el.currentSrc || el.src || '';
      if (want && cur.indexOf(want) === -1) return false;
      return el.readyState >= 2;
    }
    if (ready()) { attempt(); return; }
    var tries = 0;
    var timer = setInterval(function () {
      if (window.__bbPlayResultSeq !== seq) { clearInterval(timer); return; }
      tries++;
      if (ready()) { clearInterval(timer); attempt(); }
      else if (tries > 240) { clearInterval(timer); attempt(); }
    }, 25);
  };
})();
</script>
''')

    def _tab_style(active):
        if active:
            return ('color: var(--text-primary); background: var(--bg-elevated); '
                    'border: 1px solid var(--border-subtle); padding: 4px 12px; '
                    'border-radius: 7px; font-size: 12.5px;')
        return ('color: var(--text-secondary); background: transparent; '
                'border: 1px solid var(--border-subtle); padding: 4px 12px; '
                'border-radius: 7px; font-size: 12.5px;')

    def _chip_style(active):
        if active:
            return ('color: var(--on-accent); background: var(--accent); '
                    'border: 1px solid var(--accent); border-radius: 5px; '
                    'padding: 1px 9px; font-size: 11.5px; min-height: 0;')
        return ('color: var(--text-secondary); background: transparent; '
                'border: 1px solid transparent; border-radius: 5px; '
                'padding: 1px 9px; font-size: 11.5px; min-height: 0;')

    # 布局状态：在构建期就要存在（统计行/筛选/选中态被后续回调读取）
    _list_sel = {"idx": None}
    _list_filter = {"mode": "all", "q": ""}
    _stats_row_holder = {'row': None}
    _tabs = {}
    _drawer_state = {"open": False}
    _queue_open = {'open': False}
    _review_save = {"busy": False, "text": "更改自动保存", "error": False}
    # AI 复核（独立后台任务）的按钮显隐状态
    _verify_ui = {"running": False}
    # 标定模式（拖拽框选）：只有显式进入后才接受画面上的鼠标拖拽，
    # 平时点画面不会误加标定点；拖出有效矩形即自动完成并退出。
    _calib_mode = {"on": False, "drag": None, "dock": None}

    with ui.column().classes('app-shell workspace-empty w-full p-0 gap-0') as app_shell:
        # ====== YOLO 自检横幅（失败时醒目提示 + 确认重启） ======
        if not YOLO_SELFCHECK["ok"]:
            def _do_restart_service():
                """重启服务：分离启动新进程（延迟 1s 等旧进程退出释放端口）后硬退出旧进程。

                旧实现 os.execv 在 Windows 上不保证旧进程 socket 立即释放，
                新进程绑定同一端口可能失败导致服务下线（semantics 与 Unix 不同）。
                """
                try:
                    import subprocess
                    if getattr(sys, "frozen", False):
                        # 打包后直接重启 exe 自身
                        _inner = [sys.executable]
                    else:
                        _inner = [sys.executable, '-u', str(ROOT / 'demo_nicegui.py')]
                    subprocess.Popen(
                        [sys.executable, '-u', '-c',
                         'import subprocess,sys,time;time.sleep(1.0);'
                         'sys.exit(subprocess.call(%r))' % (_inner,)],
                        creationflags=state.SBOX)
                except Exception as e:
                    # timer 回调线程内失败不应静默（否则点击无响应无从排查）
                    ui.notify(f'重启失败: {e}，请手动重启服务', type='negative', position='top')
                    return
                # 硬退出：跳过清理钩子立即释放端口/句柄，新进程 1s 后接管
                os._exit(0)

            def _on_confirm_restart():
                restart_dialog.close()
                ui.notify('正在重启服务，请稍后刷新页面…', type='info', position='top')
                # 延迟 1 秒让通知先送达浏览器
                ui.timer(1.0, _do_restart_service, once=True)

            with ui.row().classes('w-full items-center gap-2 px-3 py-2').style(
                    'flex-shrink: 0; background: var(--err-weak); border-bottom: 1px solid var(--err-soft);'):
                ui.icon('error', color='red-5').classes('text-sm flex-shrink-0')
                ui.label(f'{YOLO_SELFCHECK["msg"]} | 请检查显卡驱动/CUDA 环境后重启服务').classes(
                    'text-xs flex-1').style('color: var(--err)')
                ui.button('重启服务', on_click=lambda: restart_dialog.open()).props('dense unelevated').classes(
                    'text-xs flex-shrink-0').style('background: var(--err-soft); color: white')

            with ui.dialog() as restart_dialog, ui.card().classes('w-80'):
                ui.label('确认重启服务？').classes('text-sm font-bold')
                ui.label('将以相同参数重新启动进程并重新执行 YOLO 自检（适用于修复显卡驱动/CUDA 环境后）。').classes(
                    'text-xs mt-1').style('color: var(--text-secondary)')
                with ui.row().classes('w-full justify-end gap-2 mt-3'):
                    ui.button('取消', on_click=restart_dialog.close).props('flat').classes(
                        'text-xs').style('color: var(--text-secondary)')
                    ui.button('确认重启', on_click=_on_confirm_restart).classes('text-xs').style(
                        'background: var(--err-soft); color: white')

        # ====== 顶栏（56px）======
        with ui.row().classes('app-topbar w-full'):
            with ui.row().classes('studio-brand items-center gap-2'):
                ui.image('/assets/logo/icon_32.png').classes('w-9 h-9 rounded-lg')
                with ui.column().classes('gap-0'):
                    ui.label('球赛剪辑').classes('studio-title font-bold')
                    ui.label('VIDEO REVIEW').classes('workspace-eyebrow')
            with ui.column().classes('file-info min-w-0 gap-0'):
                file_title = ui.label('未加载视频').classes('text-[13.5px] font-semibold truncate').style(
                    'color: var(--text-primary); max-width: 260px;')
                file_sub = ui.label('选择视频或文件夹').classes('text-[11.5px] truncate file-sub').style(
                    'color: var(--text-tertiary); max-width: 260px;')
            meta_duration = ui.label('—').classes('meta-pill')
            meta_res = ui.label('—').classes('meta-pill')
            meta_fps = ui.label('—').classes('meta-pill')
            # 标定入口：从视频画面左上角挪到顶栏正中（绝对居中，不挤压左右两侧）
            with ui.row().classes('calib-dock items-center gap-2') as calib_dock:
                calib_toggle = ui.button(
                    '框选篮筐', icon='crop_free',
                    on_click=lambda: _toggle_calib()).props('flat dense no-caps')
                auto_calib_btn = ui.button(
                    '自动标定', icon='auto_awesome',
                    on_click=lambda: _on_auto_calib()).props('flat dense no-caps')
                calib_dock_hint = ui.label('').classes('calib-dock-hint')
            calib_dock.set_visibility(False)
            ui.space()
            pending_pill = ui.label('待审 0').classes('pending-pill')
            ui.button(icon='add', on_click=lambda: _set_drawer(True)).props(
                'flat dense round').classes('import-action').tooltip('导入录像')
            ui.button('场次库', icon='video_library', on_click=lambda: _open_history()).props('flat dense no-caps').classes(
                'history-action text-xs').style('color: var(--text-secondary);')
            queue_toggle_btn = ui.button('队列', icon='view_list', on_click=lambda: _set_queue_open()).props(
                'flat dense no-caps').classes('queue-toggle text-xs').tooltip('打开片段队列')
            ui.button('设置', icon='tune', on_click=lambda: _set_drawer(True)).props('flat dense no-caps').classes(
                'settings-action text-xs').style('color: var(--text-secondary);')
            detect_btn = ui.button('开始识别', on_click=lambda: _on_detect()).props('dense no-caps').classes(
                'detect-action text-xs font-bold').style('background: var(--accent); color: var(--bg-canvas); padding: 6px 14px;')
            # AI 复核独立任务：仅在复核运行/排队时出现，取消只影响复核（P1-5）
            verify_stop_btn = ui.button('取消复核', on_click=lambda: _on_cancel_verify()).props(
                'flat dense no-caps').classes('text-xs hidden').style(
                'color: var(--warn-soft); border: 1px solid var(--warn-border);')

        # ====== 错误横幅（P1-6：错误统一走横幅，状态栏只留简短进度）======
        with ui.row().classes('app-banner w-full') as app_banner:
            ui.icon('error', color='red-4').classes('text-sm flex-shrink-0')
            banner_text = ui.label('').classes('banner-text')
            ui.button('关闭', on_click=lambda: app_banner.classes(remove='show')).props(
                'flat dense no-caps').classes('banner-close text-[11px]')

        # ====== 场次工作台：审核主区 + 片段队列 ======
        with ui.row().classes('app-workspace w-full'):
            # ---------- 右侧片段队列 ----------
            with ui.column().classes('app-pane clip-queue'):
                with ui.column().classes('app-pane-head w-full gap-1'):
                    with ui.row().classes('w-full items-center justify-between gap-2'):
                        with ui.column().classes('gap-0'):
                            ui.label('片段队列').classes('text-sm font-bold').style('color: var(--text-primary)')
                            list_count_label = ui.label('共 0 · 已标 0').classes('text-[11px]').style(
                                'color: var(--text-tertiary)')
                        ui.button(icon='close', on_click=lambda: _set_queue_open(False)).props(
                            'flat dense round').classes('queue-close').tooltip('收起队列')
                    queue_progress = ui.linear_progress(value=0, show_value=False).props(
                        'rounded').classes('queue-progress w-full my-2')
                    # 批量/多节切换：识别进行中也能切到已完成视频的快照审核
                    # （快照模式只读该视频结果，不占用全局结果集，故不受任务锁限制；
                    # 旧 UI 的视频列表在主面板常驻，重构后挪进了参数抽屉，
                    # 这里补一个常驻入口）
                    batch_switch = ui.select(options={}, value=None).props(
                        'dense outlined').classes('w-full text-xs')
                    batch_switch.on_value_change(lambda e: _on_batch_select_change(e))
                    batch_switch.visible = False
                    with ui.row().classes('queue-filters w-full items-center gap-1'):
                        chip_all = ui.button('全部', on_click=lambda: _set_filter('all')).props(
                            'flat dense no-caps').classes('queue-filter filter-active').style(_chip_style(True))
                        chip_pending = ui.button('待审 0', on_click=lambda: _set_filter('pending')).props(
                            'flat dense no-caps').classes('queue-filter').style(_chip_style(False))
                        chip_kept = ui.button('保留 0', on_click=lambda: _set_filter('kept')).props(
                            'flat dense no-caps').classes('queue-filter').style(_chip_style(False))
                        chip_rej = ui.button('误报', on_click=lambda: _set_filter('rejected')).props(
                            'flat dense no-caps').classes('queue-filter').style(_chip_style(False))
                        with ui.button(icon='more_horiz').props('flat dense round').classes('queue-more').tooltip('AI 筛选'):
                            with ui.menu().props('auto-close'):
                                chip_uncertain = ui.button('AI 待定 0', on_click=lambda: _set_filter('uncertain')).props(
                                    'flat dense no-caps').classes('queue-filter').style(_chip_style(False))
                                chip_ai = ui.button('AI 通过', on_click=lambda: _set_filter('ai-ok')).props(
                                    'flat dense no-caps').classes('queue-filter').style(_chip_style(False))
                    filter_input = ui.input(placeholder='搜索时间码，如 4:16').props(
                        'dense outlined').classes('w-full text-xs')
                    filter_input.on_value_change(lambda e: _on_filter_search(e.value))
                    stats_row = ui.row().classes('queue-stats w-full items-center gap-2 flex-wrap')
                    _stats_row_holder['row'] = stats_row
                with ui.column().classes('queue-scroll w-full flex-1 overflow-y-auto gap-1 p-2').style('min-height: 0;'):
                    result_container = ui.column().classes('w-full gap-1')

            # ---------- 中：播放器 ----------
            with ui.column().classes('app-pane center review-focus is-empty') as review_focus:
                with ui.column().classes('video-stage w-full flex-1 items-center justify-center gap-0').style(
                        'min-height: 0; padding: 14px 18px; overflow: hidden;'):
                    with ui.column().classes('workspace-intro items-center') as workspace_intro:
                        with ui.column().classes('welcome-layout gap-0'):
                            with ui.row().classes('welcome-hero items-center no-wrap'):
                                with ui.column().classes('welcome-copy gap-0'):
                                    ui.label('YOUR COURTSIDE WORKSPACE').classes('welcome-kicker')
                                    ui.label('每一场比赛，\n都值得好好回看。').classes('intro-title')
                                    ui.label('导入录像，识别进球片段，再逐球完成审核与剪辑。').classes(
                                        'intro-subtitle')
                                    with ui.row().classes('welcome-actions items-center gap-3'):
                                        ui.button('导入比赛录像', icon='north_east',
                                            on_click=lambda: _set_drawer(True)).props(
                                            'unelevated no-caps').classes('intro-import')
                                        ui.button('打开场次库', icon='video_library',
                                            on_click=lambda: _open_history()).props(
                                            'flat no-caps').classes('welcome-history')
                                    ui.label('本地处理  ·  逐球审核  ·  一键导出').classes('welcome-note')
                                with ui.column().classes('welcome-visual items-center justify-center'):
                                    with ui.row().classes('court-head w-full items-center justify-between'):
                                        ui.label('BASKETBALL CLIPPER').classes('court-wordmark')
                                        ui.label('REVIEW / 01').classes('court-index')
                                    ui.html('''
                                        <svg class="court-art" viewBox="0 0 620 390" role="img" aria-label="篮球场战术示意图">
                                          <defs>
                                            <linearGradient id="courtWash" x1="0" y1="1" x2="1" y2="0">
                                              <stop offset="0" stop-color="#2d3833"/>
                                              <stop offset="1" stop-color="#1c2622"/>
                                            </linearGradient>
                                          </defs>
                                          <rect x="10" y="10" width="600" height="370" rx="4" fill="url(#courtWash)"/>
                                          <g fill="none" stroke="#d6ded5" stroke-opacity=".58" stroke-width="2">
                                            <rect x="30" y="30" width="560" height="330"/>
                                            <path d="M310 30v330"/>
                                            <circle cx="310" cy="195" r="57"/>
                                            <rect x="30" y="105" width="112" height="180"/>
                                            <rect x="478" y="105" width="112" height="180"/>
                                            <path d="M142 105a90 90 0 0 1 0 180 M478 105a90 90 0 0 0 0 180"/>
                                            <path d="M30 78a118 118 0 0 1 0 234 M590 78a118 118 0 0 0 0 234"/>
                                          </g>
                                          <g fill="none" stroke="#f18a53" stroke-width="3">
                                            <path d="M111 295 218 218 306 178 385 132" stroke-dasharray="8 8"/>
                                            <circle cx="111" cy="295" r="7" fill="#f18a53"/>
                                            <circle cx="218" cy="218" r="7" fill="#f18a53"/>
                                            <circle cx="306" cy="178" r="7" fill="#f18a53"/>
                                            <circle cx="385" cy="132" r="10" fill="#f18a53"/>
                                          </g>
                                          <path d="M385 112v40m-14-20h28" stroke="#fff4e9" stroke-width="3" stroke-linecap="round"/>
                                          <circle cx="421" cy="114" r="18" fill="#f18a53"/>
                                          <path d="M403 114h36M421 96c-10 10-10 26 0 36m0-36c10 10 10 26 0 36" fill="none" stroke="#8c482c" stroke-width="1.5"/>
                                        </svg>
                                    ''').classes('court-art-wrap w-full')
                                    with ui.row().classes('court-caption w-full items-center justify-between'):
                                        ui.label('从镜头到集锦').classes('court-caption-title')
                                        ui.label('01 — 03').classes('court-caption-index')
                            with ui.row().classes('welcome-workflow items-stretch'):
                                for number, title, detail in (
                                        ('01', '导入录像', '选择本地比赛视频'),
                                        ('02', '识别进球', '框选篮筐与篮网'),
                                        ('03', '审核剪辑', '逐球标记并导出')):
                                    with ui.row().classes('workflow-step items-start gap-3'):
                                        ui.label(number).classes('step-number')
                                        with ui.column().classes('gap-1'):
                                            ui.label(title).classes('step-title')
                                            ui.label(detail).classes('step-copy')
                    preview_image = ui.interactive_image(
                        source='data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7',
                    ).classes('video-preview w-full rounded-xl bg-black').style(
                        'aspect-ratio: 16/9; object-fit: contain; '
                        'max-width: calc(52vh * 16 / 9); margin: 0 auto')
                    # preload=auto：换源后尽快开始缓冲，减少点击片段到首帧的空窗
                    result_video_el = ui.video(src='').props('preload=auto').classes(
                        'video-preview w-full rounded-xl hidden result-video-el').style(
                        'aspect-ratio: 16/9; max-width: calc(52vh * 16 / 9); margin: 0 auto')
                    highlights_video_el = ui.video(src='').classes('video-preview w-full rounded-xl hidden').style(
                        'aspect-ratio: 16/9; max-width: calc(52vh * 16 / 9); margin: 0 auto')
                    progress_container = ui.column().classes(
                        'w-full hidden items-center justify-center').style(
                        'aspect-ratio: 16/9; max-width: calc(52vh * 16 / 9); margin: 0 auto')
                    with progress_container:
                        progress_text = ui.label('检测中...').classes('text-base font-semibold').style(
                            'color: var(--accent)')
                        progress_bar = ui.linear_progress(show_value=False).classes('w-64 mt-2')
                        progress_detail = ui.label('').classes('text-[11px] mt-1').style(
                            'color: var(--text-secondary)')
                        # P1 边跑边审提示：首个实时片段落盘后出现，点击直达结果页
                        live_hint_btn = ui.button(
                            '', on_click=lambda: _open_live_result_pane()).props(
                            'flat dense no-caps').classes('hidden').style(
                            'color: var(--accent); border: 1px solid var(--accent-border); '
                            'background: var(--accent-weak); border-radius: var(--radius); '
                            'height: var(--ctl-h); font-size: var(--fs-sm); '
                            'margin-top: 6px; padding: 0 12px;')
                with ui.column().classes('frame-tools w-full gap-1') as frame_selector_strip:
                    frame_select_container = ui.row().classes('w-full items-center gap-3 hidden')
                    with frame_select_container:
                        frame_slider = ui.slider(min=0, max=0, step=1, value=0).classes('flex-1')
                        frame_pos_label = ui.label('帧 0').classes('text-[11px] font-mono').style(
                            'min-width: 132px; text-align: right; flex-shrink: 0; '
                            'color: var(--text-secondary)')
                    ui.label('点击时间轴跳转').classes('timeline-hint text-[10.5px]').style(
                        'color: var(--text-tertiary)')
                with ui.row().classes('frame-tools frame-operations w-full items-center gap-2 flex-wrap').style(
                        'flex: 0 0 auto; padding: 4px 18px 14px;'):
                    ui.button('− 1 帧', on_click=lambda: _nudge_frame(-1)).props(
                        'flat dense no-caps').classes('text-[11.5px]').style(
                        'color: var(--text-secondary); border: 1px solid var(--border-subtle);')
                    ui.button('+ 1 帧', on_click=lambda: _nudge_frame(1)).props(
                        'flat dense no-caps').classes('text-[11.5px]').style(
                        'color: var(--text-secondary); border: 1px solid var(--border-subtle);')
                    ui.element('div').style('width: 1px; height: 22px; background: var(--border-subtle);')

            # ---------- 审核台：固定在视频下方 ----------
            with ui.column().classes('app-pane inspector review-console') as _inspector_col:
                with ui.row().classes('app-pane-head w-full items-center gap-2'):
                    ui.label('审核台').classes('text-sm font-bold shrink-0').style('color: var(--text-primary)')
                    insp_tc_label = ui.label('—').classes('text-[11.5px] font-mono shrink-0').style(
                        'color: var(--text-tertiary)')
                    # 原来底栏的状态文字 / 任务进度 / 取消，合并进审核台标题行
                    result_status = ui.label('').classes('review-status truncate').style(
                        'color: var(--text-secondary); min-width: 0;')
                    with ui.row().classes('items-center gap-2 hidden cursor-pointer') as batch_progress_strip:
                        ui.icon('sync', color='accent').classes('text-sm animate-spin')
                        batch_mini_bar = ui.linear_progress(value=0, show_value=False).props(
                            'instant-feedback').classes('review-mini-bar').style('max-width: 90px;')
                        batch_mini_text = ui.label('后台识别中').classes(
                            'text-[11px] flex-shrink-0').style('color: var(--text-secondary)')
                    with ui.row().classes('items-center gap-2 hidden') as hl_progress_strip:
                        ui.icon('movie', color='accent').classes('text-sm')
                        hl_mini_bar = ui.linear_progress(value=0, show_value=False).props(
                            'instant-feedback').classes('review-mini-bar').style('max-width: 90px;')
                        hl_mini_text = ui.label('集锦生成中').classes(
                            'text-[11px] flex-shrink-0').style('color: var(--text-secondary)')
                    footer_cancel_btn = ui.button('取消', on_click=lambda: _footer_cancel()).props(
                        'flat dense no-caps').classes('review-cancel').style(
                        'color: var(--text-secondary);')
                with ui.row().classes('review-body w-full') as inspector_body:
                    with ui.row().classes('review-summary w-full items-center gap-3'):
                        with ui.column().classes('review-summary-info gap-1'):
                            review_position = ui.label('还没有选中片段').classes('workspace-eyebrow')
                            with ui.row().classes('items-center gap-2 no-wrap'):
                                review_time = ui.label('—').classes('review-time font-mono')
                                # AI 集成分：有分数时显示在时间码右侧
                                review_ai_score = ui.label('').classes('review-ai-score hidden')
                            review_verdict = ui.label('从右侧队列开始审核').classes('review-verdict')
                            save_label = ui.label('更改自动保存').classes('review-save')
                        # 2×2 宫格：视图切换 + 补跑 AI + AI 详情（不挤在标题行里）
                        with ui.element('div').classes('review-quick-grid'):
                            _tab_preview = ui.button('原始预览', on_click=lambda: _show_right_pane('preview')).props(
                                'flat dense no-caps').style(_tab_style(True))
                            _tab_result = ui.button(
                                '结果片段',
                                on_click=lambda: _open_result_pane()).props(
                                'flat dense no-caps').style(_tab_style(False))
                            _tabs.update({'preview': _tab_preview, 'result': _tab_result})
                            # 单球补跑：只给当前预览的这一球重跑复核（不动其它片段）
                            ai_backfill_btn = ui.button(
                                '补本球', icon='bolt',
                                on_click=lambda: _on_backfill_verify(only_current=True)).props(
                                'flat dense no-caps').classes('review-ai-backfill').tooltip(
                                '只给当前片段补跑 AI 复核；整场补跑在「AI 详情」里')
                            review_evidence = ui.button(
                                'AI 详情', icon='analytics',
                                on_click=lambda: _open_evidence()).props('flat dense no-caps')
                            # 集锦视图：并入审核台视图切换组（原悬浮在视频上方左上的 tab-bar 已移除），
                            # 只有生成过集锦后才显示（默认 hidden 不占格）
                            def _on_tab_hl():
                                # 切回集锦时恢复播放（切走时被 pause，回来若只切可见性就停在原地）
                                _show_right_pane('highlights')
                                highlights_video_el.run_method('play')
                            _tab_hl = ui.button('集锦', on_click=_on_tab_hl).props(
                                'flat dense no-caps').style(_tab_style(False)).classes('hidden')
                            _tabs.update({'highlights': _tab_hl})
                    with ui.column().classes('review-fields gap-2'):
                        # 进球归属：打分后自动弹人物框（见 _on_set_points），
                        # 卡片上也有 👤 按钮可随时改，这里不再占一行
                        # 集锦导出行：原在中间按钮列，挪到右列
                        # （导出按人物筛选，与归属是同一组语义）
                        with ui.row().classes('review-export w-full items-center gap-2 hidden') as export_row:
                            ui.label('集锦').classes('review-field-label')
                            hl_person_select = ui.select(
                                {'': '全部人物'}, value='').props('dense outlined standout').classes(
                                'export-person text-[11px]').style('max-width: 118px;')
                            ui.button('导出集锦', on_click=lambda: _on_highlights()).props(
                                'flat dense no-caps').classes('export-action text-[11px] font-bold').style(
                                'background: var(--accent); color: #fff;')
                            ui.button('整场集锦', on_click=lambda: _on_fullgame_highlights()).props(
                                'flat dense no-caps').classes('text-[11px]').style(
                                'color: var(--text-secondary); border: 1px solid var(--border-subtle);').tooltip(
                                '合并文件夹内全部视频（四节）导出：按当前人物筛选，输出 '
                                '{文件夹名}-{人物}-highlights.mp4')
                            ui.button('打开输出目录', on_click=lambda: _open_output_dir()).props(
                                'flat dense no-caps').classes('text-[11px] shrink-0').style(
                                'color: var(--text-secondary);')
                        # 漏检补录：放在「进球归属」下面，补录与审核同一视线
                        with ui.row().classes('review-insert w-full items-center gap-2 hidden') as insert_row:
                            ui.label('补录').classes('review-field-label')
                            insert_input = ui.input(
                                placeholder='4:16.5 / 256.5'
                            ).classes('review-insert-input').props('dense outlined').on(
                                'keydown.enter', lambda: _on_insert_goal())
                            insert_btn = ui.button('插入进球', on_click=lambda: _on_insert_goal()).props(
                                'flat dense no-caps').classes('review-insert-btn')
                            insert_undo_btn = ui.button('撤销', on_click=lambda: _on_remove_manual()).props(
                                'flat dense no-caps').classes('review-insert-undo')
                # 中列：上一条/下一条 + 误报，下面一行「本球得分」
                # （得分原本在右列，挪到中间与 × 误报同一视线；「✓ 进球」与得分重复已去掉）
                with ui.column().classes('review-actions w-full gap-1'):
                    with ui.row().classes('review-actions-main w-full items-center gap-2'):
                        with ui.element('div').classes('review-grid-nav'):
                            review_prev = ui.button('← 上一条', on_click=lambda: _navigate_clip(-1)).props(
                                'flat dense no-caps').classes('review-prev text-xs')
                            review_next = ui.button('下一条 →', on_click=lambda: _navigate_clip(1)).props(
                                'flat dense no-caps').classes('review-next text-xs')
                            # 误报放在导航下方整行：判误报后会自动跳到下一条（审核流水线节奏）
                            review_reject = ui.button('× 误报', on_click=lambda: _on_mark_clip(_sel_idx(), 'mark_reject')).props(
                                'unelevated no-caps').classes('review-reject')
                    with ui.row().classes('review-score w-full items-center gap-2'):
                        ui.label('本球得分').classes('review-field-label')
                        score_buttons = {}
                        for pts in (1, 2, 3):
                            score_buttons[pts] = ui.button(f'{pts} 分',
                                on_click=lambda e, n=pts: _on_set_points(_sel_idx(), n)).props(
                                'unelevated no-caps').classes('score-button')
                        score_clear = ui.button('未记分', on_click=lambda: _on_set_points(_sel_idx(), 0)).props(
                            'flat dense no-caps').classes('score-clear')

        with ui.dialog() as evidence_dialog, ui.card().classes('evidence-dialog'):
            with ui.row().classes('w-full items-center justify-between'):
                ui.label('AI 与检测证据').classes('text-lg font-bold')
                ui.button('关闭', on_click=evidence_dialog.close).props('flat dense no-caps')
            evidence_body = ui.column().classes('evidence-content w-full gap-2')

        # ====== 参数抽屉（右侧 344px，覆盖三栏）======
        with ui.column().classes('params-drawer') as params_drawer:
            with ui.row().classes('w-full items-center gap-2').style(
                    'padding: 13px 15px; border-bottom: 1px solid var(--border-subtle); flex: 0 0 auto;'):
                ui.label('参数').classes('text-sm font-bold').style('color: var(--text-primary)')
                ui.space()
                ui.button(icon='close', on_click=lambda: _set_drawer(False)).props(
                    'flat dense round').classes('params-close').tooltip('关闭')
            with ui.column().classes('w-full flex-1 overflow-y-auto gap-2').style(
                    'min-height: 0; padding: 14px 15px;'):
                ui.label('视频源').classes('cfg-group w-full')
                path_input = ui.input(value=state.DEFAULT_VIDEO, placeholder='文件路径或文件夹').classes(
                    'w-full').props('dense outlined')
                info_text = ui.label('').classes('text-[11px] font-mono').style(
                    'color: var(--text-secondary)')
                calib_status = ui.label('').classes('text-[11px] font-mono').style(
                    'color: var(--text-secondary)')
                with ui.row().classes('w-full gap-2'):
                    ui.button('加载', on_click=lambda: _on_load()).classes('source-load-action flex-1 text-xs no-caps').props(
                        'flat').style('background: var(--bg-elevated); color: var(--text-secondary);')
                    ui.button('重置', on_click=lambda: _on_reset()).classes('text-xs no-caps').props(
                        'flat').style('background: var(--bg-elevated); color: var(--text-secondary);')
                resume_hint = ui.label('').classes('text-[11px] text-center w-full').style(
                    'color: var(--accent)')
                resume_hint.visible = False
                batch_panel = ui.column().classes('w-full gap-1 hidden')
                with batch_panel:
                    batch_select = ui.select(options={}, value=None).classes('w-full').props(
                        'outlined dense')
                    batch_checks = ui.column().classes(
                        'w-full gap-0 max-h-[150px] overflow-y-auto')
                    batch_check_hint = ui.label('').classes('text-[11px]').style(
                        'color: var(--text-tertiary)')
                    with ui.row().classes('w-full gap-2'):
                        ui.button('保存标定', on_click=lambda: _on_batch_save_calib()).classes(
                            'flex-1 text-xs no-caps').props('flat').style(
                            'background: var(--bg-elevated); color: var(--text-secondary);')
                        batch_run_btn = ui.button('批量识别', on_click=lambda: _on_batch_run()).classes(
                            'batch-detect-action flex-1 text-xs font-bold no-caps').props('flat').style(
                            'background: var(--accent); color: var(--bg-canvas);')

                ui.label('常用').classes('cfg-group w-full')
                with ui.column().classes('w-full gap-0'):
                    ball_conf = ui.slider(min=0.1, max=0.9, value=0.2, step=0.05).classes('w-full')
                    ui.label().bind_text_from(ball_conf, 'value', lambda v: f'置信度: {v:.2f}').classes(
                        'cfg-hint')
                    min_gap = ui.slider(min=1.0, max=10.0, value=2.0, step=0.5).classes('w-full')
                    ui.label().bind_text_from(min_gap, 'value', lambda v: f'进球间隔: {v:.1f}s').classes(
                        'cfg-hint')
                    ai_verify_switch = ui.switch(
                        'AI 复核（四臂）', value=goal_verifier.is_enabled()).classes('w-full text-xs')
                    # "正在程序化同步开关"守卫：开关状态是进程级全局量，
                    # 其他标签页修改后由 timer 同步，避免回环触发 on_value_change。
                    _syncing_ai_switch = {"on": False}

                    def _on_ai_toggle(e):
                        if _syncing_ai_switch["on"]:
                            return  # timer 的同步写入，不是用户操作
                        goal_verifier.set_enabled(bool(e.value))
                        if e.value:
                            _set_status('AI 识别已开启：检测时自动跑四臂复核', 'ok')
                        else:
                            _set_status('AI 识别已关闭：检测时不再自动复核；已有分数照常显示，仍可手动补跑', 'info')
                        # 徽标与分诊计数随开关即时变化（整列表重建交给下一帧）
                        _refresh_result_cards_soon()
                    ai_verify_switch.on_value_change(_on_ai_toggle)
                    ui.label('关闭后不跑四臂打分，检测更快；已有分数与历史标签保留，重开即时恢复').classes(
                        'cfg-hint')
                    # 整场补跑入口（审核台那个按钮只补当前这一球）
                    _all_backfill_btn = ui.button(
                        '全部补跑 AI', icon='auto_awesome',
                        on_click=lambda: _on_backfill_verify(False)).props(
                        'flat dense no-caps').classes('cfg-hint').style('align-self: flex-start;')
                    ui.label('给本场还没有 AI 分数的片段整场补跑（已打分的不重算）').classes('cfg-hint')

                with ui.expansion('高级（重新检测后生效）', value=False).classes('w-full').props('dense') as exp_advanced:
                    with ui.column().classes('w-full gap-1'):
                        with ui.row().classes('w-full gap-2'):
                            start_frame = ui.number(label='起始帧', value=0, format='%d').classes('flex-1')
                            end_frame = ui.number(label='结束帧(0=末尾)', value=0, format='%d').classes('flex-1')
                        skip_yolo_switch = ui.switch('条件跳过 (篮筐无运动时跳过YOLO, 大幅提速)',
                                                     value=True).classes('w-full text-xs')
                        ui.label('篮筐区域无运动像素时跳过 YOLO 推理').classes('cfg-hint')
                        auto_threshold_switch = ui.switch('自适应阈值', value=True).classes('text-xs')
                        ui.label('前30秒预热自动计算阈值').classes('cfg-hint')
                        diff_threshold = ui.slider(min=5, max=40, value=15, step=5).classes('w-full')
                        diff_threshold_label = ui.label().classes('cfg-hint')
                        min_circularity = ui.slider(min=0.0, max=0.8, value=0.35, step=0.05).classes('w-full')
                        ui.label().bind_text_from(min_circularity, 'value', lambda v: f'圆形度: {v:.2f}').classes('cfg-hint')
                        min_in_hoop_frames = ui.slider(min=1, max=6, value=2, step=1).classes('w-full')
                        ui.label().bind_text_from(min_in_hoop_frames, 'value', lambda v: f'进框帧数: {v}').classes('cfg-hint')
                        min_blob_area = ui.slider(min=10, max=200, value=30, step=10).classes('w-full')
                        ui.label().bind_text_from(min_blob_area, 'value', lambda v: f'最小斑块: {v}').classes('cfg-hint')
                        search_margin = ui.slider(min=20, max=150, value=80, step=10).classes('w-full')
                        ui.label().bind_text_from(search_margin, 'value', lambda v: f'搜索范围: {v}px').classes('cfg-hint')

                        def _sync_diff_threshold(auto_on):
                            # 直接用 .style 切颜色，比 classes(add/remove) 更稳
                            _accent = 'var(--accent)'
                            _gray = 'var(--text-secondary)'
                            if auto_on:
                                diff_threshold.props('disable')
                                diff_threshold_label.set_text('帧差阈值: 自动（预热后计算）')
                                diff_threshold.style(f'color: {_accent}')
                            else:
                                diff_threshold.props(remove='disable')
                                diff_threshold_label.set_text(f'帧差阈值: {diff_threshold.value}')
                                diff_threshold.style(f'color: {_gray}')
                        auto_threshold_switch.on_value_change(lambda e: _sync_diff_threshold(e.value))

                        def _on_diff_threshold_change(e):
                            if not auto_threshold_switch.value:
                                diff_threshold_label.set_text(f'帧差阈值: {e.value}')
                        diff_threshold.on_value_change(_on_diff_threshold_change)
                        _sync_diff_threshold(True)

                ui.label('集锦').classes('cfg-group w-full')
                with ui.column().classes('w-full gap-0'):
                    hl_pre_roll = ui.slider(min=0, max=10, value=5, step=1).classes('w-full')
                    ui.label().bind_text_from(hl_pre_roll, 'value', lambda v: f'提前: {v:.0f}s').classes(
                        'cfg-hint')
                    hl_post_roll = ui.slider(min=0, max=10, value=5, step=1).classes('w-full')
                    ui.label().bind_text_from(hl_post_roll, 'value', lambda v: f'延后: {v:.0f}s').classes(
                        'cfg-hint')
                    hl_min_gap = ui.slider(min=1, max=30, value=8, step=1).classes('w-full')
                    ui.label().bind_text_from(hl_min_gap, 'value', lambda v: f'合并间隔: {v:.0f}s').classes(
                        'cfg-hint')

        # ====== 历史记录弹窗（全宽表格）======
        with ui.dialog() as history_dialog, ui.card().classes('w-full p-0 gap-0').style(
                'max-width: 880px; background: var(--bg-surface); '
                'border: 1px solid var(--border-strong); border-radius: 14px;'):
            with ui.row().classes('w-full items-center gap-2').style(
                    'padding: 14px 16px; border-bottom: 1px solid var(--border-subtle);'):
                ui.label('历史记录').classes('text-sm font-bold').style('color: var(--text-primary)')
                ui.space()
                ui.button('刷新', on_click=lambda: _refresh_history()).props(
                    'flat dense no-caps').classes('text-[11.5px]').style(
                    'color: var(--text-secondary); border: 1px solid var(--border-subtle);')
                ui.button('关闭', on_click=history_dialog.close).props(
                    'flat dense no-caps').classes('text-[11.5px]').style(
                    'color: var(--text-secondary); border: 1px solid var(--border-subtle);')
            with ui.row().classes('w-full items-center gap-2').style(
                    'padding: 8px 12px; background: var(--bg-elevated); '
                    'border-bottom: 1px solid var(--border-subtle);'):
                ui.label('日期 · 节次').classes('text-[10.5px] font-bold').style(
                    'flex: 0 0 34%; color: var(--text-tertiary);')
                ui.label('进球').classes('text-[10.5px] font-bold').style(
                    'flex: 0 0 9%; color: var(--text-tertiary);')
                ui.label('待确认').classes('text-[10.5px] font-bold').style(
                    'flex: 0 0 9%; color: var(--text-tertiary);')
                ui.label('标签').classes('text-[10.5px] font-bold').style(
                    'flex: 1; color: var(--text-tertiary);')
                ui.label('最后修改').classes('text-[10.5px] font-bold').style(
                    'flex: 0 0 17%; color: var(--text-tertiary);')
                ui.label('').style('flex: 0 0 60px;')
            history_list = ui.column().classes('w-full gap-0').style('max-height: 64vh; overflow-y: auto;')







    # ====== 事件处理函数 ======
    def _set_status(text, kind='info'):
        """设置底栏状态文本并切换颜色（ok=绿 / err=红 / busy=青 / info=灰）。

        P1-6 反馈分层：进度/结果留在状态栏，错误额外弹顶栏横幅（不会被后续
        进度消息冲掉），操作成功的小确认走 toast（见 _toast）。
        """
        result_status.set_text(text)
        _color_map = {
            'ok': 'var(--ok)',
            'err': 'var(--err)',
            'busy': 'var(--busy)',
        }
        result_status.style(f'color: {_color_map.get(kind, "var(--text-secondary)")}')
        if kind == 'err':
            banner_text.set_text(text)
            app_banner.classes(add='show')
        elif kind in ('ok', 'info'):
            app_banner.classes(remove='show')

    def _toast(msg, kind='ok'):
        """操作确认类反馈（打标/导出/复制等）：短 toast，不占状态栏。"""
        _type = {'ok': 'positive', 'err': 'negative', 'busy': 'primary'}.get(kind, 'dark')
        ui.notify(msg, type=_type, position='bottom-right', timeout=1600)

    def _on_cancel_verify():
        """取消独立 AI 复核：只置复核专用的取消标志，不影响检测/批量任务。"""
        state.verify_cancel_event.set()
        verify_stop_btn.set_text('正在取消...')
        verify_stop_btn.disable()
        _set_status('已请求取消 AI 复核（检测结果不受影响）', 'busy')

    # ========== 公共辅助：切换右侧视频区可见性（避免每处重复 4 行 classes 切换，也避免遗漏） ==========
    # 当前右栏显示的面板（页级）：timer 里的"后台任务进度自动接管"要先看它，
    # 否则每 0.4s 无条件切 progress 会把本页正在播放的片段/集锦顶掉。
    _right_pane = {"mode": "preview"}
    # P1 实时出片：记录上次渲染时的片段数，检测中数量变化才重建列表
    _live_clip_n = {"n": 0}
    _live_first = {"active": False, "notified": False, "hint": ""}
    # 批量边跑边审：跟踪当前正在识别的视频与片段数，切视频/新增片段时同步卡片
    _live_batch = {"active": False, "video": None, "n": -1,
                   "notified": False, "hint": ""}

    def _is_live_review():
        """当前是否处于允许边跑边审的实时识别任务（单视频或批量）。"""
        return (state.live_progress.get("detect") is not None
                or state.live_progress.get("batch") is not None)
    # 结果播放器当前已加载的片段路径：同路径再次点击时不再 set_source
    # （每次换源都要注销旧媒体路由、销毁并重建浏览器解码管线，连续审核尤卡）
    _result_src = {"path": None}

    def _play_result_video_when_ready():
        """换源后等前端 <video> 真正拿到新 src 且缓冲到可播放再 play。

        NiceGUI 的 video.js 在 Vue updated 钩子里才把 computed_src 写进 DOM，
        服务端 set_source() 后立刻 run_method('play') 会打到旧/空 src 上。
        """
        try:
            _want = getattr(result_video_el, 'auto_route', None) or ''
            ui.run_javascript(
                'window.__bbPlayResultVideo && window.__bbPlayResultVideo('
                + json.dumps(_want) + ')')
        except Exception:
            try:
                result_video_el.run_method('play')
            except Exception:
                pass

    def _open_result_pane():
        """先进结果页并刷新列表：刷新会把选中行落到第一行，随后 _show_right_pane
        才能在无已加载源时自动起播该行（顺序反过来会因选中行还是空而不起播）。"""
        _refresh_result_cards()
        _show_right_pane('result')

    def _open_live_result_pane():
        """进度页「已实时生成 N 个片段」入口：若正看已完成快照，切回当前识别视频。"""
        if _is_live_review():
            _cards_video["path"] = None
            _list_sel["idx"] = None
            _reset_list_filter()
        _open_result_pane()

    def _reset_highlights_view():
        """切场次/重跑识别后旧集锦已不属于当前结果：暂停清源并隐藏「集锦」页签。"""
        try:
            highlights_video_el.run_method('pause')
        except Exception:
            pass
        try:
            highlights_video_el.set_source('')
        except Exception:
            pass
        try:
            _tab_hl.classes(add='hidden')
        except Exception:
            pass
        if _right_pane["mode"] == 'highlights':
            _show_right_pane('preview')

    def _sync_after_view_switch():
        """切换查看的场次/快照后同步播放器与集锦入口。

        列表已换成另一场时，旧源（上一场的片段/集锦）不能继续留在 <video> 里；
        若当前正停在结果页，还要自动播放新列表的选中行。
        """
        _reset_highlights_view()
        try:
            _cur_paths = {c.get("path") for c in _cards_clips()}
            if _result_src["path"] not in _cur_paths:
                _result_src["path"] = None
                try:
                    result_video_el.run_method('pause')
                except Exception:
                    pass
                try:
                    result_video_el.set_source('')
                except Exception:
                    pass
        except Exception:
            pass
        if _right_pane["mode"] == 'result':
            _auto_idx = _list_sel.get("idx")
            if isinstance(_auto_idx, int):
                ui.timer(0, lambda _i=_auto_idx: _on_preview_clip(_i), once=True)

    def _sync_insert_row():
        """补录输入行的显隐只看「有没有可预览的视频」，不跟随右侧面板模式。

        原先它由 _show_right_pane 一并控制，插入一次后只要面板切到进度/结果
        （批量/复核在跑时会自动切），这一行就被藏起来且再也不会自己回来。
        """
        if (state.video_state.get('total') or 0) > 1:
            insert_row.classes(remove='hidden')
        else:
            insert_row.classes(add='hidden')

    def _set_queue_open(open_state=None):
        if open_state is None:
            open_state = not _queue_open['open']
        _queue_open['open'] = bool(open_state)
        if _queue_open['open']:
            app_shell.classes(add='queue-open')
        else:
            app_shell.classes(remove='queue-open')

    def _sync_workspace_mode(mode=None):
        """Keep the import page out of the way while a video is loading."""
        active = bool(_cards_video["path"] or state.video_state.get('path')
                      or mode == 'progress')
        if not active and _queue_open['open']:
            _set_queue_open(False)
        app_shell.classes(add='workspace-loaded' if active else 'workspace-empty',
                          remove='workspace-empty' if active else 'workspace-loaded')
        review_focus.classes(add='has-video' if active else 'is-empty',
                             remove='is-empty' if active else 'has-video')
        workspace_intro.set_visibility(not active)

    def _show_right_pane(mode):
        """右侧 4 个元素互斥显示：'preview' | 'result' | 'highlights' | 'progress' | None（preview fallback）。"""
        modes = {'preview', 'result', 'highlights', 'progress'}
        if mode not in modes:
            mode = 'preview'
        _sync_workspace_mode(mode)
        if _right_pane["mode"] == mode:
            # 已是目标态：不再重复下发 classes。timer 每 0.4s 调用一次，
            # 若无脑重发，前端会持续收到没有变化的样式更新（反复"强制切换"）
            return
        _right_pane["mode"] = mode
        # 切走的视频先暂停：hidden 只是不显示，<video> 仍在解码/持有解码器，
        # 与切换后的目标视频抢 GPU 解码配额（审核时表现为播放卡顿）
        for _el, _name in [(result_video_el, 'result'), (highlights_video_el, 'highlights')]:
            if _name != mode:
                try:
                    _el.run_method('pause')
                except Exception:
                    pass
        # 全部先隐藏（一次性 remove/add，比每处写 4 行稳）
        for el, name in [(preview_image, 'preview'),
                         (result_video_el, 'result'),
                         (highlights_video_el, 'highlights'),
                         (progress_container, 'progress')]:
            if name == mode:
                el.classes(remove='hidden')
            else:
                el.classes(add='hidden')
        # 帧选择器跟随预览图显隐（仅已加载多帧视频时才有意义）
        # 同时给外层条目标记 calibrating：审核模式下该条为空，CSS 会整体隐藏，
        # 避免悬浮条压住视频自带的进度条
        if mode == 'preview' and (state.video_state.get('total') or 0) > 1:
            frame_select_container.classes(remove='hidden')
            frame_selector_strip.classes(add='calibrating')
        else:
            frame_select_container.classes(add='hidden')
            frame_selector_strip.classes(remove='calibrating')
        # 补录输入行独立同步（见 _sync_insert_row 的说明）
        _sync_insert_row()
        # 进「结果片段」时若还没有正在播的片段 → 自动播当前选中行，
        # 否则 <video> 没有源，用户看到的就是一块黑屏。
        # 切了场次/重新检测后旧源不属于当前列表，要先清掉旧源（否则同块 <video>
        # 会残留上一场的画面且因 _result_src 非空而不触发自动起播）。
        if mode == 'result':
            try:
                _cur_paths = {c.get("path") for c in _cards_clips()}
                if _result_src["path"] not in _cur_paths:
                    _result_src["path"] = None
                    try:
                        result_video_el.run_method('pause')
                    except Exception:
                        pass
                    try:
                        result_video_el.set_source('')
                    except Exception:
                        pass
                _auto_idx = _list_sel.get("idx")
                _clips = _cards_clips()
                if isinstance(_auto_idx, int) and 0 <= _auto_idx < len(_clips):
                    _sel_path = _clips[_auto_idx].get("path")
                    if _result_src["path"] and _result_src["path"] == _sel_path:
                        # 同一片段已在播放器里：切回结果页时直接恢复播放
                        _play_result_video_when_ready()
                    else:
                        ui.timer(0, lambda _i=_auto_idx: _on_preview_clip(_i), once=True)
            except Exception:
                pass
        # 顶部 tab 高亮跟随四态（progress 时三段都不选中）
        _sync_tab_styles(mode)

    def _auto_show_progress():
        """timer 里的进度自动接管：用户正看着 result/highlights 时不动右栏。

        进度槽（state.live_progress）是进程级共享的，任何标签页的 timer 都能看到
        别的页面/刷新前发起任务的进度；若无条件切 progress，他页正在播放的
        快照片段或集锦就会被每 0.4s 顶掉一次。用户想回进度视图可点左侧迷你进度条
        （那里是显式的 _show_right_pane('progress')）。
        """
        if _right_pane["mode"] in ('result', 'highlights'):
            return
        _show_right_pane('progress')

    # ====== 帧选择器逻辑 ======
    _frame_sel = {"busy": False, "pending": None}

    def _fmt_frame_pos(idx, total, fps):
        m, s = divmod(idx / max(fps, 1e-6), 60)
        return f'帧 {idx} / {max(total - 1, 0)}  {int(m):02d}:{s:04.1f}'

    def _sync_frame_selector():
        """视频加载后同步滑块范围/位置（各加载路径已将 current_frame 重置为 0）。"""
        total = int(state.video_state.get('total') or 0)
        _sync_insert_row()
        if total <= 1:
            frame_select_container.classes(add='hidden')
            frame_selector_strip.classes(remove='calibrating')
            return
        frame_slider._props.update({'min': 0, 'max': total - 1, 'step': 1})
        frame_slider.set_value(0)
        frame_slider.update()
        frame_pos_label.set_text(_fmt_frame_pos(0, total, state.video_state.get('fps') or 30.0))
        frame_select_container.classes(remove='hidden')
        frame_selector_strip.classes(add='calibrating')

    async def _on_frame_slider_change(e):
        """拖动选帧：更新 current_frame 并刷新预览。拖动用 catch-up：解码中只记 pending。"""
        idx = int(e.value)
        total = int(state.video_state.get('total') or 0)
        if total > 0:
            idx = max(0, min(idx, total - 1))
        frame_pos_label.set_text(_fmt_frame_pos(idx, total, state.video_state.get('fps') or 30.0))
        if state.current_task() is not None:
            return
        if _frame_sel["busy"]:
            _frame_sel["pending"] = idx
            return
        _frame_sel["busy"] = True
        # 本次拖动锁定的视频源：preview_frame 是"检查后执行"——它在 worker 线程里
        # 读 state.video_state 的 path，而 await 期间别的标签页可能已换视频，
        # 那样解码出来的是另一路视频的画面，会张冠李戴地写进本页预览
        _src = state.video_state.get("path")
        try:
            from nicegui import run
            while True:
                target = _frame_sel["pending"]
                _frame_sel["pending"] = None
                if target is None:
                    target = idx
                if state.current_task() is not None or state.video_state.get("path") != _src:
                    # 任务已启动或视频已被换成别的源：这次读帧对本页已无意义，放弃
                    break
                state.video_state["current_frame"] = int(target)
                result = await run.io_bound(detection.preview_frame, int(target))
                if state.video_state.get("path") != _src:
                    break  # await 期间源被换掉：这张属于旧视频，不能贴到新预览上
                if result is not None and result[0] is not None:
                    preview_image.set_source(video_utils.frame_to_base64(result[0]))
                if _frame_sel["pending"] is None:
                    break
        finally:
            _frame_sel["busy"] = False

    frame_slider.on_value_change(_on_frame_slider_change)

    # ====== 手动插入进球（补漏检）======
    # 为什么需要：YOLO/状态机再好也会漏球（实测硬帧上主档会整窗无证据）。人工补一个
    # 时间点比继续堆检测规则划算；补齐后候选列表按时间排序，集锦与整场导出自动带上。
    async def _jump_to_ts(ts):
        """把预览跳到指定秒（真正刷帧由 slider 的 on_value_change 负责）。"""
        fps = float(state.video_state.get('fps') or 30.0)
        total = int(state.video_state.get('total') or 0)
        idx = int(round(float(ts) * fps))
        if total > 0:
            idx = max(0, min(idx, total - 1))
        state.video_state['current_frame'] = idx
        frame_pos_label.set_text(_fmt_frame_pos(idx, total, fps))
        _show_right_pane('preview')
        frame_slider.set_value(idx)

    async def _on_insert_goal():
        snap_vp = _cards_video["path"]
        clips_override = None
        goals_override = None
        if snap_vp is not None:
            # 批量快照模式：直接补录到当前查看的那场（历史已落盘，可安全写）
            snap = state.batch_results.get(snap_vp)
            if not snap:
                _set_status('该视频没有可用的检测结果，无法补录', 'err')
                return
            vp_target = snap_vp
            clips_override = snap["clips"]
            goals_override = snap["goals"]
        else:
            vp_target = state.video_state.get("path")
            if vp_target is None:
                _set_status('请先加载视频', 'err')
                return
        text = (insert_input.value or '').strip()
        if not text:
            if vp_target != state.video_state.get("path"):
                _set_status('当前查看的是其它场次的快照，请输入要补录的时间点', 'err')
                return
            # 留空 = 用当前帧：看完画面直接补录，不用手算秒数
            fps = float(state.video_state.get('fps') or 30.0)
            text = f"{(int(state.video_state.get('current_frame') or 0) / max(fps, 1e-6)):.3f}"
        # 批量/单视频检测进行中允许补录（与 √/×/得分一致，标注在收尾统一补写）；
        # 其它任务（加载/集锦）仍走全局任务锁互斥。
        _live_task = state.current_task() in ('detect', 'batch')
        token = 0 if _live_task else _try_acquire('manual')
        if not _live_task and not token:
            return
        from nicegui import run
        try:
            ok, msg, ts = await run.io_bound(
                detection.add_manual_goal, text, video_path=vp_target,
                clips_override=clips_override, goals_override=goals_override)
        except Exception as ex:
            ok, msg, ts = False, f"插入失败: {ex}", None
        finally:
            if token:
                state.release_task(token)   # 锁归本次操作：同步业务函数内部不释放
        if ok:
            insert_input.set_value('')
            _refresh_result_cards()
            _sync_insert_row()   # 插入后仍要留在原处（不靠右栏模式控制）
            _set_status(msg, 'ok')
            if ts is not None and vp_target == state.video_state.get("path"):
                await _jump_to_ts(ts)
        else:
            _set_status(msg, 'err')

    async def _on_remove_manual(idx=None):
        if _cards_video["path"] is not None:
            _set_status('快照模式下不能撤销，请先切回单视频', 'err')
            return
        clips = _cards_clips()
        ts = None
        if isinstance(idx, int) and 0 <= idx < len(clips):
            ts = clips[idx].get("ts")
        else:
            text = (insert_input.value or '').strip()
            if text:
                ts = detection.parse_ts(text)
            else:
                fps = float(state.video_state.get('fps') or 30.0)
                ts = (int(state.video_state.get('current_frame') or 0) / max(fps, 1e-6))
        if ts is None:
            _set_status('请输入要撤销的时间点（4:16.5 / 256.5），或直接点卡片上的 ✕', 'err')
            return
        token = _try_acquire('manual')
        if not token:
            return
        from nicegui import run
        try:
            ok, msg = await run.io_bound(detection.remove_manual_goal, ts)
        except Exception as ex:
            ok, msg = False, f"撤销失败: {ex}"
        finally:
            state.release_task(token)
        _refresh_result_cards()
        if ok and _right_pane["mode"] == 'result':
            _sync_after_view_switch()
        _set_status(msg, 'ok' if ok else 'err')

    # ====== 全局任务互斥：锁在 services.state（进程级，跨页面连接/刷新共享）======
    # 旧实现 _busy 是页面函数局部变量：NiceGUI 每个连接/刷新独立执行页面函数，
    # 刷新后旧检测线程还在跑、新页面锁为空可再启动任务 → 并发写全局 state。
    def _task_label(task):
        return {'detect': '开始识别', 'batch': '批量识别',
                'highlights': '生成集锦', 'load': '加载视频',
                'manual': '插入进球'}.get(task, '后台任务')

    def _try_acquire(task):
        """尝试占用任务锁；已有任务运行则提示并返回 0。返回值为 token（传给后台函数）。"""
        token = state.try_acquire_task(task)
        if not token:
            _set_status(f'「{_task_label(state.current_task())}」正在进行，请等待完成或取消', 'err')
        return token

    def _refuse_if_busy():
        """轻量操作守卫：有任务运行时提示并返回 True（调用方直接 return）。"""
        cur = state.current_task()
        if cur is not None:
            _set_status(f'「{_task_label(cur)}」正在进行，请稍后再试', 'err')
            return True
        return False

    async def _on_load():
        if _refuse_if_busy():
            return
        path = path_input.value
        # 文件夹路径 → 批量标定 + 批量识别模式
        if path and os.path.isdir(path.strip().strip('"')):
            files = video_utils.scan_video_files(path)
            if not files:
                _set_status('文件夹内没有找到视频文件', 'err')
                return
            # 切换到批量模式：把显示别名指到空场次 + 同步 UI 空列表
            # （否则 _on_batch_load_video 异步生成预览期间，UI 会一直残留上一个视频的进球卡片）
            # 不能 .clear() 当前场次的列表——那清掉的是"上一个视频"自己的场次，
            # 已完成的审核结果会从内存里消失（历史里还有，但快照/人工删减就丢了）
            state.activate_session(None)
            _cards_video["path"] = None  # 离开快照查看模式
            _list_sel["idx"] = None
            _reset_list_filter()
            _reset_highlights_view()
            _refresh_result_cards()
            state.batch_files = files
            state.batch_calibs = {}
            state.batch_current_video = None
            # 不清上一轮批量场次：重载目录后仍可点回已完成视频审核；
            # 真正重跑时由 batch 任务按本轮勾选的路径逐个重置
            # 单节勾选：保留本会话里仍存在的勾选（重载同一目录不会被重置成全选）；
            # 首次加载 / 换了目录（交集为空）→ 默认全选
            state.batch_selected &= set(files)
            if not state.batch_selected:
                state.batch_selected = set(files)
            # 跨会话复用标定：批量标定落盘缓存（cache/batch_calibs.json）+ 历史记录
            # 两个来源回填，回填后列表直接显示 ✓、可直接批量识别
            _n_cal = detection.backfill_batch_calibs()
            batch_panel.classes(remove='hidden')
            _refresh_batch_list()
            # 自动加载第一个视频（同时同步下拉框）
            await _on_batch_load_video(files[0])
            _cal_hint = f'，已恢复 {_n_cal} 个标定' if _n_cal else ''
            _set_status(f'批量模式 | 扫描到 {len(files)} 个视频{_cal_hint}，逐个标定后批量识别', 'info')
            return
        # 单视频文件路径 → 原有流程（清空批量状态，避免写历史误带 batch_idx）
        # 必须占任务锁：io_bound 期间事件循环会让出，双击「加载」会并发跑两个
        # load_video 线程并发改 video_state/calib（批量路径 _on_batch_load_video
        # 同样持锁，旧实现唯独此路径只检查不占锁）
        token = _try_acquire('load')
        if not token:
            return
        batch_panel.classes(add='hidden')
        batch_switch.visible = False  # 左栏「切换视频」只在批量模式有意义
        state.batch_files = []
        state.batch_calibs = {}
        state.batch_current_video = None
        state.batch_selected = set()
        # 单视频加载只切换当前视图；已完成的批量场次仍可从列表回看审核。
        # 批量任务开始时会自行清理上一轮批量快照。
        _cards_video["path"] = None  # 离开快照查看模式
        # 重要：state.last_goal_clips/last_goals/kept_goal_indices 的清空
        #       已下沉到 detection.load_video 业务层（切视频即清空），UI 层不再重复
        #       以避免 frame is None 分支漏清空导致旧数据残留
        # 开容器 + seek + 解码第 0 帧在大视频上可达数百 ms~秒级，
        # 走 io_bound 避免阻塞 UI 事件循环（与批量加载路径一致）
        from nicegui import run
        try:
            frame, info = await run.io_bound(detection.load_video, path,
                                             task_token=token)
        except Exception as _e:
            import traceback
            frame, info = None, f"❌ 加载视频异常: {_e}\n{traceback.format_exc()}"
            state.release_task(token)  # io_bound 未启动/启动即异常时后台 finally 不会执行
        # 正常路径锁由 load_video 内部 finally 释放（锁归任务本体）
        if frame is not None:
            # 切换视频：仅清 UI 卡片容器缓存（state 已由 load_video 清空）
            _list_sel["idx"] = None
            _reset_list_filter()
            _reset_highlights_view()
            _refresh_result_cards()
            b64 = video_utils.frame_to_base64(frame)
            preview_image.set_source(b64)
            _show_right_pane('preview')
            _sync_frame_selector()
        else:
            # 加载失败也必须刷新卡片（state 已在 load_video 里清空，UI 要同步显示空列表）
            _refresh_result_cards()
        info_text.set_text(info)
        calib_status.set_text('拖动滑块选择帧，点「框选篮筐」后拖出篮筐+篮网的范围' if frame is not None else info)
        # 更新断点续识别提示
        if frame is not None and state.video_state["path"]:
            _cp = state.load_checkpoint(state.video_state["path"])
            if _cp is not None:
                _cf = _cp.get("current_frame", 0)
                _ng = len(_cp.get("detector_state", {}).get("goals", []))
                resume_hint.set_text(f"💡 发现未完成检测（帧 {_cf}，{_ng} 球），点击识别可从断点继续")
                resume_hint.visible = True
            else:
                resume_hint.visible = False
        else:
            resume_hint.visible = False

    def _batch_check_hint_text():
        return (f'已勾选 {len(state.batch_selected)}/{len(state.batch_files)}'
                f'（批量识别只跑勾选的视频）')

    def _on_batch_check(video_path, checked):
        """单节勾选回调：只改 state.batch_selected，不动列表与标定。"""
        if checked:
            state.batch_selected.add(video_path)
        else:
            state.batch_selected.discard(video_path)
        batch_check_hint.set_text(_batch_check_hint_text())

    def _refresh_batch_list():
        """刷新批量下拉框：三态标记（☑已完成n球 / ✓已标定 / ○未标定），保留当前选中。"""
        if not state.batch_files:
            return
        cur_val = batch_select.value if batch_select.value in state.batch_files else None

        def _label(f):
            name = os.path.basename(f)
            if f in state.batch_results:  # 流水线快照：本轮批量已完成
                return f'☑ {name} ({len(state.batch_results[f]["goals"])}球)'
            if f in state.batch_calibs:
                return f'✓ {name}'
            return f'○ {name}'

        # 用 dict（值->标签）作为 options：dict 时 select 的值才是纯路径字符串；
        # 若用 [(值,标签)] 列表，NiceGUI 会把整个元组当值，导致加载失败
        _opts = {f: _label(f) for f in state.batch_files}
        batch_select.set_options(_opts, value=cur_val)
        # 左栏常驻切换框同步（识别中审核另一节走这里，见建页处注释）
        batch_switch.set_options(_opts, value=cur_val)
        batch_switch.visible = True
        # 单节勾选：路径被移出目录后清掉残留，与 batch_files 保持一致
        state.batch_selected &= set(state.batch_files)
        batch_checks.clear()
        with batch_checks:
            for f in state.batch_files:
                ui.checkbox(_label(f), value=f in state.batch_selected,
                            on_change=lambda e, fp=f: _on_batch_check(fp, e.value)) \
                    .classes('text-xs').props('dense')
        batch_check_hint.set_text(_batch_check_hint_text())

    _batch_loading = False  # 防重入（set_value 可能触发 change 事件）
    _batch_sel_sync = {"on": False}  # 两处下拉互写时的回环保护

    def _sync_batch_sel(path):
        """同步左栏常驻下拉与参数抽屉下拉的选中值（只在值不同时写，防回环）。"""
        if not path or _batch_sel_sync["on"]:
            return
        _batch_sel_sync["on"] = True
        try:
            for _sel in (batch_select, batch_switch):
                if _sel.value != path:
                    _sel.set_value(path)
        finally:
            _batch_sel_sync["on"] = False

    # 当前结果卡片显示的视频：None=全局模式（单视频/批量最后结果）
    # 非空=批量快照模式（流水线：后台检测继续跑，前台确认该视频的快照结果）
    # path: 批量快照查看的视频；pending_only: 三段分诊的「只看待确认」开关
    _cards_video = {"path": None, "pending_only": False}
    # 流水线集锦小锁在 services.state（跨页面连接共享），此处不再用页面局部 dict

    async def _on_batch_load_video(path=None):
        """加载批量视频（从下拉或列表点击）。

        若该视频已有历史检测记录（批量识别完成后再点击），
        自动加载检测结果和预览片段，无需再去历史记录里找。
        """
        nonlocal _batch_loading
        # 兼容旧版（值,标签）元组，防御性解包
        if isinstance(path, (tuple, list)):
            path = path[0]
        if _batch_loading:
            return
        if path is None:
            path = batch_select.value
        # ===== 流水线模式：批量识别运行中 =====
        # 点已完成视频 → 只切换卡片到该视频快照（纯展示，不动全局 state/标定，不打断后台检测）
        if state.current_task() == 'batch':
            if path and path == state.batch_current_video:
                # 正在识别的当前视频：回到实时全局视图（_cards_video 为 None），
                # 跟随实时切片增量刷新，可直接预览/标注（边跑边审）
                _sync_batch_sel(path)
                _cards_video["path"] = None
                _list_sel["idx"] = None
                _reset_list_filter()
                _refresh_result_cards()
                _sync_after_view_switch()
                _set_status(f'查看当前识别: {os.path.basename(path)} | 后台检测继续', 'info')
                return
            if path and path in state.batch_results:
                _sync_batch_sel(path)
                _cards_video["path"] = path
                _list_sel["idx"] = None
                _reset_list_filter()
                _refresh_result_cards()
                _sync_after_view_switch()
                _set_status(f'查看: {os.path.basename(path)} | '
                            f'{len(state.batch_results[path]["goals"])} 个进球 | 后台检测继续', 'info')
                return
            _set_status('批量识别进行中，仅可查看当前识别中或「☑已完成」的视频', 'err')
            return
        if _refuse_if_busy():
            return
        if not path:
            # 下拉框被重置（如重新扫描）时静默跳过，避免误报
            if state.batch_current_video is None:
                _set_status('请先选择视频', 'err')
            return
        if path == state.batch_current_video:
            # 已是当前视频：仅同步下拉框显示，避免重复加载
            _sync_batch_sel(path)
            return
        _batch_loading = True
        _cards_video["path"] = None  # 常规加载走全局 state，卡片回到全局模式
        token = _try_acquire('load')
        if not token:
            _batch_loading = False
            return
        try:
            _sync_batch_sel(path)
            # 若该视频已有检测结果，生成预览片段可能耗时（缓存未命中时 ~40s/50球），
            # 用 io_bound 避免阻塞 UI；同时切到进度面板给出可见反馈（旧实现
            # 进度写在隐藏容器里，界面静止像卡死）
            from nicegui import run
            _show_right_pane('progress')
            progress_bar.set_value(0.3)
            progress_text.set_text(f'正在加载 {os.path.basename(path)}...')
            progress_detail.set_text('')

            def _progress_callback(pct, msg):
                try:
                    progress_bar.set_value(max(0.3, pct / 100))
                    progress_text.set_text(f'正在加载 {os.path.basename(path)}')
                    progress_detail.set_text(msg)
                except Exception:
                    pass

            try:
                frame, info, status = await run.io_bound(
                    detection.on_batch_load_video, path, _progress_callback,
                    task_token=token)
            except Exception as _e:
                import traceback
                frame, info, status = None, "", f"❌ 加载视频异常: {_e}\n{traceback.format_exc()}"
                state.release_task(token)  # io_bound 未启动/启动即异常时后台 finally 不会执行
            _show_right_pane('preview')
            _list_sel["idx"] = None
            _reset_list_filter()
            _reset_highlights_view()
            if frame is not None:
                b64 = video_utils.frame_to_base64(frame)
                preview_image.set_source(b64)
                _sync_frame_selector()
            info_text.set_text(info)
            calib_status.set_text(status)
            # 刷新结果卡片（已检测过的视频会显示进球列表）
            _refresh_result_cards()
            # 更新断点续识别提示
            if frame is not None and state.video_state["path"]:
                _cp = state.load_checkpoint(state.video_state["path"])
                if _cp is not None:
                    _cf = _cp.get("current_frame", 0)
                    _ng = len(_cp.get("detector_state", {}).get("goals", []))
                    resume_hint.set_text(f"💡 发现未完成检测（帧 {_cf}，{_ng} 球），点击识别可从断点继续")
                    resume_hint.visible = True
                else:
                    resume_hint.visible = False
            else:
                resume_hint.visible = False
        finally:
            # 锁已下沉到 on_batch_load_video 内部 finally（锁归任务本体）：
            # 未命中片段缓存时后台会跑 ffmpeg 数十秒，其间刷新页面只会让新页面
            # 不再自动刷新（旧页面的元素操作退化为静默 no-op，协程不会被取消），
            # 后台线程照常持锁跑到结束，所以 UI 侧不能提前释放（与 detect/batch/highlights 对齐）
            _batch_loading = False

    def _on_batch_save_calib():
        if _refuse_if_busy():
            return
        status = detection.on_batch_save_calib()
        calib_status.set_text(status)
        _refresh_batch_list()
        _set_status(status, 'ok' if '已保存' in status else 'err')

    async def _on_batch_run():
        if state.current_task() == 'batch':
            # 1s 双击去抖：启动后立即再点一次是双击误触，忽略不做取消
            if time.time() - _START_STAMP["batch"] < 1.0:
                return
            # 批量中点击 → 请求取消，run_batch_detect 轮询后中断
            state.cancel_event.set()
            _CANCEL_REQ["batch"] = True  # 防 0.4s 的 timer 把按钮复位（见 _CANCEL_REQ 定义）
            batch_run_btn.set_text('正在取消...')
            batch_run_btn.disable()
            return
        if not state.batch_files:
            _set_status('请先加载文件夹', 'err')
            return
        # 单节勾选：只跑勾选的视频（列表/标定保持完整）
        _selected = [f for f in state.batch_files if f in state.batch_selected]
        if not _selected:
            _set_status('请至少勾选一个视频（批量识别只跑勾选的）', 'err')
            return
        token = _try_acquire('batch')
        if not token:
            return
        state.cancel_event.clear()
        _START_STAMP["batch"] = time.time()  # 双击去抖基准
        _CANCEL_REQ["batch"] = False  # 新一轮启动：清掉上一轮残留的取消标记
        # 进入新一轮批量：回到实时结果视图（不残留上一轮快照选中），
        # 清空当前显示别名，等后台逐场 activate_session 接管
        _cards_video["path"] = None
        _list_sel["idx"] = None
        _reset_list_filter()
        _reset_highlights_view()  # 旧结果对应的集锦失效
        state.activate_session(None)
        _live_batch.update(active=True, video=None, n=-1,
                           notified=False, hint="")
        live_hint_btn.classes(add='hidden')
        _refresh_result_cards()
        _sync_after_view_switch()
        batch_progress_strip.classes(remove='hidden')  # 显示常驻迷你进度条
        batch_mini_bar.set_value(0)
        batch_mini_text.set_text('后台识别中')
        batch_run_btn.set_text('取消')
        batch_run_btn.enable()
        state.set_live('batch', 0, '正在批量识别...')
        # 显示进度
        _show_right_pane('progress')
        progress_bar.set_value(0)
        progress_text.set_text('正在批量识别...')
        progress_detail.set_text('')

        def _progress_callback(pct, msg):
            # set_live 必须排在元素写入之前：本闭包捕获的是**启动批量那一页**的元素，
            # 中途刷新页面后这些元素所属 client 已销毁、任何写入都抛异常，而
            # except 会把它吞掉 —— 若 set_live 写在后面将永远执行不到，进程级进度
            # 槽冻结在刷新前那一刻，于是 0.4s 的 _sync_live_ui 只能反复把旧值写回
            # 新页面（表现为进度条与文字长期不动，且刷新救不回来）。
            try:
                state.set_live('batch', pct, msg)
                progress_bar.set_value(pct / 100)
                # 主行直接显示完整消息（含当前视频进度 + 整批 ETA），
                # 右侧面板被预览顶掉时迷你条仍有百分比兜底
                progress_text.set_text(msg)
                progress_detail.set_text(msg)
                # 迷你进度条同步（右侧面板被预览顶掉时，用户仍能看到后台进度）
                batch_mini_bar.set_value(pct / 100)
                batch_mini_text.set_text(f'{pct:.0f}%')
            except Exception:
                pass

        def _per_video_done(video_path, goal_count):
            """流水线回调：单个视频完成 → 更新下拉框标记 + 轻提示（不自动切换界面，不打断确认）"""
            try:
                _refresh_batch_list()
                _set_status(f'☑ {os.path.basename(video_path)} 完成 | {goal_count} 个进球 | 可点击下拉查看', 'info')
            except Exception:
                pass

        from nicegui import run
        try:
            status, ok = await run.io_bound(
                detection.run_batch_detect,
                int(start_frame.value or 0), int(end_frame.value or 0),
                ball_conf.value, min_gap.value,
                diff_threshold.value, min_circularity.value, int(min_in_hoop_frames.value),
                min_blob_area.value, search_margin.value,
                progress_callback=_progress_callback,
                auto_threshold=auto_threshold_switch.value,
                # 固定每 2 帧推理一次（原「提速模式」开关已移除）：step=3 叠加大幅
                # 条件跳过会让球穿过篮筐的几帧整段采不到 —— 20251007 勒流 1st 的
                # 2分32秒 就是这样漏的（该窗口逐帧扫描「筐上方」检出 0 个）。
                # 代价实测约 +12 s/场（裁剪@640 单次推理 18.1 ms × 多出的 662 次），
                # 占该场 detect 288 s 的 +4.2%。改小到 1 无收益（候选集与 2 完全相同）。
                yolo_step=2,
                skip_yolo_no_motion=skip_yolo_switch.value,
                per_video_callback=_per_video_done,
                task_token=token,
                video_paths=_selected)
        except Exception as _e:
            import traceback
            status = f"❌ 批量识别异常: {_e}\n{traceback.format_exc()}"
            ok = False
            state.release_task(token)  # io_bound 未启动/启动即异常时后台 finally 不会执行
        # 注意：正常路径锁由 run_batch_detect 内部 finally 释放（锁归任务本体；
        # 刷新页面只会让新页面不再自动刷这一份 UI，收尾逻辑照常执行——NiceGUI 把
        # 事件协程调度为全局任务，client 删除不会取消它）
        # 但"元素操作退化为静默 no-op"只对 set_text / classes 成立：整列表重建走的
        # clear() / remove_elements() 在 client 已销毁时会抛 RuntimeError —— 实测
        # 批量跑完前刷新页面，收尾的 _refresh_result_cards() 抛
        # "The client this element belongs to has been deleted."。故两次列表重建
        # 自带保护；状态清理(_CANCEL_REQ / state.clear_live / _cards_video)全在
        # try 之外，任何情况下都会执行。
        _CANCEL_REQ["batch"] = False  # 任务真正结束：取消标记随之失效
        batch_run_btn.set_text('批量识别')
        batch_run_btn.enable()
        batch_progress_strip.classes(add='hidden')  # 批量结束，隐藏迷你进度条
        _live_batch.update(active=False, video=None, n=-1,
                           notified=False, hint="")
        live_hint_btn.classes(add='hidden')
        state.clear_live('batch')
        # 用户若正停在「结果片段」审核已完成的快照，收尾不要把他顶回预览页
        if _right_pane["mode"] not in ('result', 'highlights'):
            _show_right_pane('preview')
        _set_status(status, 'ok' if ok else 'err')
        # 批量结束后：用户查看中的快照保留显示；否则回全局模式显示最后一个视频的结果
        if _cards_video["path"] not in state.batch_results:
            _cards_video["path"] = None
        try:
            _refresh_result_cards()
            _refresh_batch_list()
        except RuntimeError:
            # 页面已被刷新/关闭 → 没有页面需要刷新。结果早已写入历史记录，
            # 这里只是收尾 UI；吞掉异常避免日志里留下误导性的假堆栈
            pass


    # 下拉框选择视频后立即加载（无需再点「加载」按钮），直接用事件携带的新值
    async def _on_batch_select_change(e):
        # 左栏常驻下拉 / 参数抽屉下拉互相同步（只写「另一个」，避免自己触发自己）
        if e.value and not _batch_sel_sync["on"]:
            _batch_sel_sync["on"] = True
            try:
                _other = batch_switch if e.sender is batch_select else batch_select
                if _other.value != e.value:
                    _other.set_value(e.value)
            finally:
                _batch_sel_sync["on"] = False
        await _on_batch_load_video(e.value)
    batch_select.on_value_change(_on_batch_select_change)

    def _sync_calib_dock():
        """标定入口：只要加载了视频就一直可点（已标定时显示「重新框选」）。

        早先实现是「标定完就收起入口」，结果想重新调整篮筐框时没有任何门控，
        只能去设置里「重置」把标定整个清掉——现在改成常驻，重框直接覆盖。
        """
        show = bool(state.video_state.get('path'))
        if _calib_mode["dock"] != show:
            _calib_mode["dock"] = show
            calib_dock.set_visibility(show)
        if not show and _calib_mode["on"]:
            _set_calib_mode(False)
        elif show and not _calib_mode["on"]:
            _calib_toggle_label()

    def _calib_toggle_label():
        """按钮文案跟随是否已标定：未标定=框选篮筐，已标定=重新框选。"""
        calib_toggle.set_text('重新框选' if state.calib.get('hoop') else '框选篮筐')

    def _set_calib_mode(on):
        """进入/退出标定模式：只加一个 class，拖拽逻辑全在前端 JS + 一次性事件里。"""
        on = bool(on)
        if _calib_mode["on"] == on:
            return
        _calib_mode["on"] = on
        if on:
            app_shell.classes(add='calib-mode')
            calib_toggle.set_text('退出标定')
            calib_toggle.props('icon=close')
            calib_dock_hint.set_text('在画面上按住左键拖出「篮筐+篮网」的范围，松开即生效')
        else:
            app_shell.classes(remove='calib-mode')
            calib_toggle.props('icon=crop_free')
            _calib_toggle_label()
            calib_dock_hint.set_text('')

    def _toggle_calib():
        # 只有检测/批量切片会写 calib，必须挡；AI 复核/集锦不碰标定，不该连带挡住
        if state.current_task() in ('detect', 'batch'):
            calib_status.set_text('识别/切片进行中，暂不能标定')
            return
        if not state.video_state.get('path'):
            calib_status.set_text('请先加载视频')
            return
        if _calib_mode["on"]:
            _set_calib_mode(False)
            calib_status.set_text('已退出标定模式')
        else:
            _set_calib_mode(True)
            calib_status.set_text('标定模式：拖出篮筐+篮网的范围（单击不会生效）')

    async def _commit_hoop(x1, y1, x2, y2):
        """把拖出的矩形写进标定（带源/帧二次校验，避免换了视频还写旧帧）。"""
        if state.current_task() in ('detect', 'batch'):
            calib_status.set_text('识别/切片进行中，暂不能标定')
            return
        nat_w = int(state.video_state.get('width', 0) or 0)
        nat_h = int(state.video_state.get('height', 0) or 0)
        if nat_w > 0:
            x1, x2 = max(0, min(x1, nat_w - 1)), max(0, min(x2, nat_w - 1))
        if nat_h > 0:
            y1, y2 = max(0, min(y1, nat_h - 1)), max(0, min(y2, nat_h - 1))
        _src = state.video_state.get("path")
        _frame = int(state.video_state.get("current_frame") or 0)

        def _apply():
            if (state.video_state.get("path") != _src
                    or int(state.video_state.get("current_frame") or 0) != _frame):
                return None, "视频/帧已切换，本次框选未生效，请重新拖拽"
            return detection.set_hoop_rect(x1, y1, x2, y2)

        from nicegui import run
        frame, status = await run.io_bound(_apply)
        calib_status.set_text(status)
        if frame is not None and state.video_state.get("path") == _src:
            preview_image.set_source(video_utils.frame_to_base64(frame))
        if state.calib.get('hoop'):
            _set_calib_mode(False)   # 标定完成 → 自动退出，避免继续误拖
            _sync_calib_dock()


    _auto_calib_busy = {"on": False}

    async def _on_auto_calib():
        """用 hoop 模型自动检测篮筐并填充标定（失败时可继续手动框选）。"""
        if _auto_calib_busy["on"]:
            return
        if state.current_task() in ('detect', 'batch'):
            msg = '识别/切片进行中，暂不能标定'
            calib_status.set_text(msg)
            calib_dock_hint.set_text(msg)
            ui.notify(msg, type='warning', position='top')
            return
        vp = state.video_state.get('path')
        if not vp:
            msg = '请先加载视频'
            calib_status.set_text(msg)
            ui.notify(msg, type='warning', position='top')
            return
        _auto_calib_busy["on"] = True
        _set_calib_mode(False)
        started_msg = '正在自动检测篮筐，首次加载模型约需几秒…'
        calib_status.set_text('正在自动检测篮筐...')
        calib_dock_hint.set_text(started_msg)
        try:
            auto_calib_btn.set_text('检测篮筐中…')
            auto_calib_btn.disable()
        except Exception:
            pass
        ui.notify(started_msg, type='info', position='top', timeout=1800)
        from nicegui import run
        try:
            try:
                frame, status = await run.io_bound(detection.auto_calibrate_hoop, vp)
            except Exception as e:
                calib_status.set_text(f'自动标定失败: {e}')
                calib_dock_hint.set_text('自动标定失败，请手动框选篮筐')
                ui.notify(f'自动标定失败: {e}', type='negative', position='top', timeout=3000)
                return
            calib_status.set_text(status)
            if frame is not None and state.video_state.get('path') == vp:
                preview_image.set_source(video_utils.frame_to_base64(frame))
                _set_calib_mode(False)
                _sync_calib_dock()
                _show_right_pane('preview')
                calib_dock_hint.set_text('自动标定完成：已显示篮筐位置')
                ui.notify('自动标定完成：篮筐已锁定', type='positive',
                          position='top', timeout=2200)
            elif state.video_state.get('path') != vp:
                calib_dock_hint.set_text('视频已切换，本次自动标定未生效')
                ui.notify('视频已切换，本次自动标定未生效', type='warning',
                          position='top', timeout=3000)
            else:
                calib_dock_hint.set_text('未检测到篮筐，请手动框选')
                ui.notify(status or '未检测到篮筐，请手动框选', type='warning',
                          position='top', timeout=3000)
        finally:
            _auto_calib_busy["on"] = False
            try:
                auto_calib_btn.set_text('自动标定')
                auto_calib_btn.enable()
            except Exception:
                pass


    async def _poll_calib_rect():
        # 前端拖拽松手后 POST 到 /api/calib_rect；这里取走并成框
        rect = _CALIB_RECT.get('rect')
        if not rect:
            return
        _CALIB_RECT['rect'] = None
        if not _calib_mode["on"]:
            return
        await _commit_hoop(*rect)

    # 「重置」按钮 / 加载新视频后，入口显隐要跟着变
    ui.timer(0.8, _sync_calib_dock)
    ui.timer(0.35, _poll_calib_rect)

    async def _on_reset():
        # 清标定本身是同步的，且紧跟在 busy 检查之后（中间无 await），
        # 事件循环不会插入其他 handler → 这一步本来就是原子的；需要二次校验的
        # 只是随后的预览刷新（见下）
        if _refuse_if_busy():
            return
        status = detection.reset_hoop()
        calib_status.set_text(status)
        # 刷新预览（read_frame 走 io_bound，避免大视频上同步解码卡 UI）
        _src = state.video_state["path"]
        if _src:
            from nicegui import run
            _frame = int(state.video_state["current_frame"] or 0)

            def _guarded_preview():
                # preview_frame 在 worker 线程里读 video_state 的 path：若 await 期间
                # 别的标签页换了视频，解出来的是另一路画面。path 不一致就直接放弃，
                # 宁可不刷新，也不把别人的画面贴到本页（否则用户会以为标定丢了）
                if state.video_state.get("path") != _src:
                    return None, None
                return detection.preview_frame(_frame)

            result = await run.io_bound(_guarded_preview)
            if result is not None and state.video_state.get("path") == _src:
                frame, _ = result
                if frame is not None:
                    preview_image.set_source(video_utils.frame_to_base64(frame))

    async def _on_detect():
        if state.current_task() == 'detect':
            # 1s 双击去抖：启动后立即再点一次是双击误触，忽略不做取消
            # （加载/预热期取消无 checkpoint 兜底；运行超 1s 的点击仍是正常取消）
            if time.time() - _START_STAMP["detect"] < 1.0:
                return
            # 检测中点击 → 请求取消，run_detect 轮询后中断
            state.cancel_event.set()
            _CANCEL_REQ["detect"] = True  # 防 0.4s 的 timer 把按钮复位（见 _CANCEL_REQ 定义）
            detect_btn.set_text('正在取消...')
            detect_btn.disable()
            return

        # ===== 断点续识别：检查是否有未完成的检测 =====
        # B3：弹断点框前先拒绝 busy——后台任务（批量识别/加载/集锦）运行时
        # 可能正在为同一视频写 checkpoint，此刻弹"从断点继续？"并允许删断点，
        # 会与后台写 checkpoint 竞态（删掉后台正在保存的进度）。
        # 检测自身的取消已在上方 current_task()=='detect' 分支处理，此处无需再放行。
        if _refuse_if_busy():
            return
        vp = state.video_state["path"]
        if vp and state.has_checkpoint(vp):
            cp = state.load_checkpoint(vp)  # params=None 取最新
            if cp is not None:
                cf = cp.get("current_frame", 0)
                goals = cp.get("detector_state", {}).get("goals", [])
                saved_at = cp.get("saved_at", "")
                msg = (f"发现未完成检测\n"
                       f"  已处理到帧 {cf}\n"
                       f"  已检测 {len(goals)} 个进球\n"
                       f"  保存于 {saved_at}\n\n"
                       f"是否从断点继续？\n"
                       f"（点「取消」将丢弃断点并从头开始）")
                # NiceGUI 对话框
                from nicegui import ui
                # 原生 await + submit：当前版本 Dialog 无 on_hide（旧 API 已被移除，
                # 此处曾抛 AttributeError 导致弹框即崩、按钮看似无效）。
                # submit 结束等待并返回结果；客户端断开/对话框被删除时
                # _handle_delete 也会置位 submitted → await 返回 None，
                # 不会把 handler 永久挂死（与 H3 persistent+兜底同目标）。
                with ui.dialog() as dlg, ui.card().classes('p-4 gap-3'):
                    ui.label('断点续识别').classes('text-lg font-bold')
                    ui.label(msg).classes('text-sm whitespace-pre-line')
                    with ui.row().classes('w-full justify-end gap-2'):
                        ui.button('从头开始', on_click=lambda: dlg.submit(False)).props('ripple').style(
                            'background: var(--bg-elevated); color: var(--text-secondary)')
                        ui.button('继续识别', on_click=lambda: dlg.submit(True)).props('ripple').style(
                            'background: var(--accent); color: var(--bg-canvas)')
                # persistent：禁止点遮罩/ESC 关闭；外因关闭（断连等）→ submit None
                dlg.props('persistent')
                # N12：对话框是普通元素，await 结束后 NiceGUI 只把它 close（hide），
                # 不回收元素本身 → 每次点「开始识别」都会在页面树里留一个残留 dialog。
                # 放 finally 里显式 delete：异常路径也回收；delete 会触发
                # _handle_delete → submitted 置位，await 不会挂死（client 被删时
                # 该对话框已由 canary 回收，故先判 is_deleted 再删，避免重复删除）。
                try:
                    _resume_choice = await dlg
                finally:
                    if not dlg.is_deleted:
                        dlg.delete()
                if _resume_choice is None:
                    # 外因关闭（刷新断连 / 对话框被删）：用户**没有**做出选择。
                    # 绝不能与"用户选从头开始"(False) 混为一谈——那会删掉该视频
                    # 全部断点，几十分钟进度静默丢失。静默返回，下次仍会弹窗。
                    return
                if not _resume_choice:
                    # 用户明确选「从头开始」：删除该视频所有 checkpoint
                    # B3：对话框等待期间（用户在思考）可能有其他任务启动并在后台
                    # 写该视频的 checkpoint，此刻删断点会与后台写竞态。删之前
                    # 二次确认无任务运行（该检查与下方删除/占锁之间无 await，
                    # 事件循环不会插入其他 handler，判断是原子的）
                    if _refuse_if_busy():
                        return
                    state.delete_checkpoint(vp)

        token = _try_acquire('detect')
        if not token:
            return
        _cards_video["path"] = None  # 单视频检测结果显示在全局模式
        state.cancel_event.clear()
        _START_STAMP["detect"] = time.time()  # 双击去抖基准
        _CANCEL_REQ["detect"] = False  # 新一轮启动：清掉上一轮残留的取消标记
        _reset_highlights_view()  # 旧结果对应的集锦失效
        detect_btn.set_text('取消')
        detect_btn.enable()
        # 写入共享进度槽：刷新后新页面可恢复"运行中"UI（timer 轮询）
        state.set_live('detect', 0, '正在加载模型...')
        # 显示进度条
        _show_right_pane('progress')
        progress_bar.set_value(0)
        progress_text.set_text('正在加载模型...')
        progress_detail.set_text('')

        # 进度回调函数（修复 Bug#3：更新 progress_detail，让用户看到当前处理的帧/阶段）
        def _progress_callback(pct, msg):
            try:
                state.set_live('detect', pct, msg)  # 先写槽，页面销毁时元素写入会抛异常
                progress_bar.set_value(pct / 100)
                # 主行短状态 + 详情行完整消息（含帧数/ETA），避免两行重复显示同一内容
                progress_text.set_text('检测中...' if pct < 80 else '生成预览片段...')
                progress_detail.set_text(msg)
            except Exception:
                pass

        # 使用 run.io_bound 在后台线程执行，避免阻塞事件循环
        from nicegui import run
        try:
            status, ok = await run.io_bound(
                detection.run_detect,
                int(start_frame.value or 0), int(end_frame.value or 0),
                ball_conf.value, min_gap.value,
                diff_threshold.value, min_circularity.value, int(min_in_hoop_frames.value),
                min_blob_area.value, search_margin.value,
                progress_callback=_progress_callback,
                auto_threshold=auto_threshold_switch.value,
                yolo_step=2,
                skip_yolo_no_motion=skip_yolo_switch.value,
                task_token=token)
        except Exception as _e:
            import traceback
            status = f"❌ 检测异常: {_e}\n{traceback.format_exc()}"
            ok = False
            state.release_task(token)  # io_bound 未启动/启动即异常时后台 finally 不会执行
        # 注意：正常路径锁由 run_detect 内部 finally 释放（锁归任务本体；
        # 刷新页面只是新页面不再自动刷新，收尾逻辑照常执行）
        # 隐藏进度条，显示预览图（无论成功/失败/取消，都回到一致的 preview 态，避免视频重叠）；
        # 但用户若一直在「结果片段」边跑边审，检测收尾不能把他从正在播的片段页顶回预览页
        if _right_pane["mode"] not in ('result', 'highlights'):
            _show_right_pane('preview')
        if not ok and state.cancel_event.is_set():
            _set_status(status, 'info')  # 用户取消属中性提示，不用红色
        else:
            _set_status(status, 'ok' if ok else 'err')
        _CANCEL_REQ["detect"] = False  # 任务真正结束：取消标记随之失效
        detect_btn.set_text('开始识别')
        detect_btn.enable()
        state.clear_live('detect')  # 任务结束：进度槽清空，timer 复位运行态 UI
        # 无论成功/失败都刷新卡片：失败路径 run_detect 已清空 state，
        # 不刷新会残留上一个视频的卡片（点击预览静默无效）
        # 刷新页面/关标签会让旧页面 client 失效：收尾只是 UI 刷新（结果已落历史），
        # 吞掉 RuntimeError 避免日志里留下误导性堆栈（与批量结束同一口径）
        try:
            _refresh_result_cards()
            # 批量模式下用「开始识别」只跑当前一场时，列表里的完成标记也要同步，
            # 否则这一场已经识别完，下拉框仍显示「✓ 已标定」，用户以为没有结果可审
            if state.batch_files:
                _refresh_batch_list()
        except RuntimeError:
            pass

    # ===== 人物分类对话框（页面级创建一次；内容每次打开时重建） =====
    with ui.dialog() as person_dlg, ui.card().classes('p-4 gap-3 w-96'):
        person_dlg_body = ui.column().classes('w-full gap-2')
    # persistent：禁止点遮罩/ESC 关闭（与断点对话框同一防御口径）
    person_dlg.props('persistent')
    _person_dlg_idx = {"idx": None}
    # 删除人物确认框（页面级一次创建，内容每次打开重建）
    with ui.dialog() as person_del_dlg, ui.card().classes('p-4 gap-3 w-80'):
        person_del_body = ui.column().classes('w-full gap-2')
    person_del_dlg.props('persistent')

    async def _person_apply(name: str):
        """应用人物分类：写 clip + 持久化历史 labels.persons，刷新卡片。"""
        idx = _person_dlg_idx["idx"]
        _person_dlg_idx["idx"] = None
        person_dlg.close()
        if idx is None:
            return
        # 全局模式下有任务运行时拒绝（与 √/× 标记同一规则：避免与检测线程竞态）
        # 例外：单视频/批量检测进行中允许分类（P1 边跑边审，标注收尾补写历史）
        if _cards_video["path"] is None:
            if not _is_live_review() and _refuse_if_busy():
                return
        vp = _cards_video["path"]  # 取值在 await 之前：后续状态变化不应改变本次操作对象
        clips = _cards_clips()
        if not isinstance(idx, int) or not (0 <= idx < len(clips)):
            return
        view_key = _active_view_key()
        history_path = vp or state.video_state.get('path')
        from nicegui import run
        # M12：clip_action 内的 set_person 要重写整份历史文件（全量读改写 + 全局
        # 名单落盘），进球多时可达数百 ms；同步跑会冻结事件循环，连累所有标签页
        _, status = await run.io_bound(
            detection.clip_action, "set_person", idx, video_path=vp, person=name,
            clips_override=clips, history_path=history_path)
        if _active_view_key() != view_key:
            return
        _saved_ok = not _save_failed(status)
        if not _saved_ok:
            if await _sync_labels_with_retry(history_path, clips, view_key):
                status = f"人物分类已保存：{name or '已清除分类'}（已自动补写）"
                _saved_ok = True
            else:
                ui.notify('人物分类未能写入历史，请勿刷新页面后重试', type='negative')
        # 有筛选/搜索时可见性可能变化，退回整表重建保证显示正确；
        # 否则只改本行 chip（整表重建是"选人物卡一下"的主因）
        if _list_filter.get("mode") not in (None, 'all') or (_list_filter.get("q") or ''):
            _refresh_result_cards_soon()
        else:
            _update_person_local(idx, name)
        _set_status(status, 'info')
        if _saved_ok:
            await _maybe_auto_advance_video(vp)

    def _on_person_clip(idx):
        """打开人物分类对话框：已有人物快捷选择 + 自定义新人物 + 清除分类。"""
        # 开窗前先暂停播放：QDialog 的 40% 黑遮罩压在 <video> 上，浏览器会失去
        # 视频直通（overlay）层、回退到逐帧合成拷贝，此时边解码边合成最卡
        for _el in (result_video_el, highlights_video_el):
            try:
                _el.run_method('pause')
            except Exception:
                pass
        vp = _cards_video["path"]
        if vp is not None:
            snap = state.batch_results.get(vp)
            clips = snap["clips"] if snap else []
        else:
            clips = state.last_goal_clips
        if not isinstance(idx, int) or idx < 0 or idx >= len(clips):
            return
        cur = clips[idx].get("person") or ''
        # 本视频已用人物（有色 chips）+ 全局名单里的其他场次人物（灰 chips）
        in_video = sorted({c.get("person") for c in clips if c.get("person")})
        if cur and cur not in in_video:
            in_video.append(cur)
        try:
            global_persons = state.load_persons()
        except Exception:
            global_persons = []
        others = [p for p in global_persons if p and p not in in_video]
        # 人物专属色（与卡片徽章/统计行同源映射；仅本视频已用人物有色）
        color_map = _person_color_map(clips)

        body = person_dlg_body
        body.clear()
        _person_dlg_idx["idx"] = idx
        ts = clips[idx]["ts"]
        with body:
            ui.label('👤 人物分类').classes('text-base font-bold')
            ui.label(f'片段 {ts:.1f}s' + (f' · 当前: {cur}' if cur else ' · 未分类')).classes(
                'text-xs').style('color: var(--text-secondary)')

            async def _do_delete_person(name: str):
                # 关闭两层对话框：确认框 + 人物框（归属已变，需重建卡片与检查器）
                person_del_dlg.close()
                person_dlg.close()
                _person_dlg_idx["idx"] = None
                try:
                    from nicegui import run
                    ok, cleared, _ = await run.io_bound(state.remove_person, name)
                except Exception as e:
                    _set_status(f'❌ 删除人物失败: {e}', 'err')
                    return
                if not ok:
                    _set_status(f'❌ 删除人物「{name}」失败', 'err')
                    return
                try:
                    _refresh_result_cards()
                except RuntimeError:
                    pass
                _set_status(f'已删除人物「{name}」，清理历史归属 {cleared} 条', 'info')

            def _ask_delete_person(name: str):
                person_del_body.clear()
                with person_del_body:
                    ui.label(f'删除人物「{name}」？').classes('text-base font-bold')
                    ui.label('会从人物名单移除，并清除所有场次里该人物的归属标注；'
                             '进球/误报/得分标记不受影响。').classes('text-xs').style(
                        'color: var(--text-secondary)')
                    with ui.row().classes('w-full justify-end gap-2 mt-1'):
                        ui.button('取消', on_click=person_del_dlg.close).props(
                            'ripple flat dense no-caps').classes('text-xs').style(
                            'color: var(--text-secondary)')
                        ui.button('删除', on_click=lambda e, n=name: _do_delete_person(n)).props(
                            'unelevated dense no-caps').classes('text-xs').style(
                            'background: var(--err); color: #fff')
                person_del_dlg.open()

            if in_video:
                ui.label('本视频人物').classes('text-xs').style('color: var(--text-secondary)')
                with ui.row().classes('w-full flex-wrap gap-1'):
                    for p in in_video:
                        _c = color_map.get(p, _PERSON_PALETTE[0])
                        _sel = (p == cur)
                        with ui.row().classes('items-center gap-0 no-wrap').style(
                                f'border: 1px solid {_c[0]}; border-radius: 999px; '
                                f'background: {_c[1] if _sel else "transparent"};'):
                            ui.button(p, on_click=lambda e, name=p: _person_apply(name)).classes(
                                'text-xs no-caps').props('ripple flat dense').style(
                                f'color: {_c[0]}; padding: 2px 4px 2px 10px;')
                            ui.button(icon='close', on_click=lambda e, name=p: _ask_delete_person(name)).props(
                                'ripple flat dense round size=sm').classes('text-xs').style(
                                f'color: {_c[0]}; padding: 2px; min-height: 0;').tooltip('删除该人物')
            if others:
                ui.label('其他场次人物').classes('text-xs').style('color: var(--text-secondary)')
                with ui.row().classes('w-full flex-wrap gap-1'):
                    for p in others:
                        _sel = (p == cur)
                        with ui.row().classes('items-center gap-0 no-wrap').style(
                                f'border: 1px solid {"var(--accent)" if _sel else "var(--border-subtle)"}; '
                                f'border-radius: 999px; '
                                f'background: {"var(--accent-muted)" if _sel else "transparent"};'):
                            ui.button(p, on_click=lambda e, name=p: _person_apply(name)).classes(
                                'text-xs no-caps').props('ripple flat dense').style(
                                'color: var(--text-secondary); padding: 2px 4px 2px 10px;')
                            ui.button(icon='close', on_click=lambda e, name=p: _ask_delete_person(name)).props(
                                'ripple flat dense round size=sm').classes('text-xs').style(
                                'color: var(--text-secondary); padding: 2px; min-height: 0;').tooltip('删除该人物')
            with ui.row().classes('w-full items-center gap-2'):
                new_name = ui.input(placeholder='输入新人物名').props('dense outlined').classes(
                    'flex-1').style('color: var(--text-primary)')

                async def _add_new():
                    # _person_apply 已改成协程（内部走 io_bound 落盘），这里必须 await，
                    # 否则协程被丢弃：既不落盘也不刷新（RuntimeWarning 之外无任何反馈）
                    name = (new_name.value or '').strip()
                    if name:
                        await _person_apply(name)
                ui.button('添加并使用', on_click=_add_new).props('ripple dense').classes(
                    'text-xs no-caps').style('background: var(--accent); color: var(--bg-canvas)')
                new_name.on('keydown.enter', lambda e: _add_new())
            with ui.row().classes('w-full justify-between gap-2 mt-1'):
                ui.button('清除分类' if cur else '不分类',
                          on_click=lambda: _person_apply('')).props('ripple flat dense').classes(
                    'text-xs no-caps').style(
                    'color: var(--text-secondary); border: 1px solid var(--border-subtle)')

                def _cancel_person():
                    _person_dlg_idx["idx"] = None
                    person_dlg.close()
                ui.button('取消', on_click=_cancel_person).props('ripple flat dense').classes(
                    'text-xs').style('color: var(--text-secondary)')
        person_dlg.open()

    def _toggle_pending_only():
        """三段分诊：只看中间带（无人工/模型标记的片段）——由左栏筛选 chips 驱动。"""
        _set_filter('all' if _list_filter["mode"] == 'pending' else 'pending')

    def _refresh_result_cards_soon():
        """把整列表重建推到下一帧（M12）。

        √/× 单击的耗时分两块：落盘（已挪到 io_bound）与整列表元素的删除+重建
        （进球多时数百 ms，只能在事件循环里做）。用 0 间隔的一次性 timer 让出
        当前事件循环轮次：状态栏的"已标记"反馈先上屏，重建不在同一轮里挤占；
        once 的 timer 触发后会自行从父槽移除，不会像 N12 的对话框那样累积元素。
        """
        ui.timer(0, _refresh_result_cards, once=True)

    # ============ 卡片局部更新（方案 A）与乐观更新（方案 B）的支持设施 ============
    # 背景：√/× 原先每点一次都走 _refresh_result_cards 整列表重建。88 张卡片 =
    # 上千个元素，重建耗时数百毫秒；期间被点击的按钮已被移出 DOM、新按钮刚建出来，
    # 浏览器只在 mousedown/mouseup 落在同一元素上才触发 click —— 这几百毫秒里的
    # 点击会真丢。改为：标记只更新那一张卡片的 3 个元素 + 顶部统计行（约 6 个元素）。
    _card_widgets = {}          # idx -> {'card': 行元素, 'keep': btn, 'rej': btn}
    # 缩略图后台填充队列：重建列表时收集「无缓存缩略图」的行，
    # 由页面级 timer 每 tick 解码一张（每次重建都会重置队列，避免堆积旧元素）
    _thumb_pending = []

    def _cards_clips():
        """当前卡片列表的数据源（与 _refresh_result_cards 同一规则：快照优先）。"""
        vp = _cards_video["path"]
        if vp is not None:
            snap = state.batch_results.get(vp)
            return snap["clips"] if snap else []
        return state.last_goal_clips

    def _eff_mark(c):
        """屏幕上呈现的标记（AI 的 auto 标记照常显示：开关只管检测时跑不跑）。"""
        return c.get("mark")

    def _mark_btn_style(on, kind):
        """√/× 按钮的两种外观（on=已标记）。与建卡时写死的样式同一份口径。"""
        if kind == 'keep':
            _fg, _bd, _bg = 'var(--ok)', 'var(--ok-border)', 'var(--ok-weak)'
        else:
            _fg, _bd, _bg = 'var(--err)', 'var(--err-border)', 'var(--err-weak)'
        return (f'color: {_fg if on else "var(--text-secondary)"}; '
                f'border: 1px solid {_bd if on else "var(--border-subtle)"}; '
                f'background: {_bg if on else "transparent"}')

    def _card_style(mark, selected=False):
        """行外框：√ 绿 / × 红 + 半透明 / 未标记 中性；选中行左侧 3px 高亮条。

        opacity 每次都显式写：element.style() 是**合并**语义（本次没提到的属性不会
        被清除）。局部更新是往同一个元素反复写样式，若只在 × 分支写 opacity，
        先点 × 再点 √ 就会残留半透明 —— 边框变绿了但整行还是灰的。
        """
        _bg = 'var(--accent-muted)' if selected else 'var(--bg-surface)'
        if mark == 'keep':
            _bd, _op = '1px solid var(--ok-border)', '1'
        elif mark == 'reject':
            _bd, _op = '1px solid var(--err-border)', '0.55'
        elif selected:
            _bd, _op = '1px solid var(--accent)', '1'
        else:
            _bd, _op = '1px solid transparent', '1'
        _shadow = 'box-shadow: inset 3px 0 0 var(--accent);' if selected else ''
        # 行高按内容定：缩略图 26px + 上下 3px ≈ 32px，列表一屏能多看 4~5 个球
        return (f'margin: 0; padding: 3px 7px; border-radius: 7px; background: {_bg}; '
                f'opacity: {_op}; border: {_bd}; {_shadow}')

    def _stats_payload():
        """统计行 / 人物下拉 / 导出提示共用的一份计数（口径单一来源，避免两处漂移）。"""
        _clips = _cards_clips()
        _ai_on = goal_verifier.is_enabled()
        n_keep = sum(1 for c in _clips if _eff_mark(c) == "keep")
        n_reject = sum(1 for c in _clips if _eff_mark(c) == "reject")
        person_counts = {}
        for c in _clips:
            p = c.get("person")
            if p:
                person_counts[p] = person_counts.get(p, 0) + 1
        # 得分：只统计 √ 片段（得分本身也是"进了"的表达，× 不算）
        _person_points = {}
        _team_points = 0
        for c in _clips:
            if _eff_mark(c) != "keep":
                continue
            try:
                _p = int(c.get("points") or 0)
            except (TypeError, ValueError):
                _p = 0
            if _p <= 0:
                continue
            _team_points += _p
            _who = c.get("person")
            if _who:
                _person_points[_who] = _person_points.get(_who, 0) + _p
        n_person = sum(person_counts.values())
        n_pending = len(_clips) - n_keep - n_reject
        if n_keep:
            _hint = f'导出集锦：{n_keep} 个 √ 片段'
        elif n_reject:
            _hint = f'导出集锦：{n_pending} 个未标片段（× 已排除）'
        else:
            _hint = f'导出集锦：全部 {len(_clips)} 个（标记 √ 后只导 √）'
        return {
            'n_keep': n_keep, 'n_reject': n_reject, 'n_pending': n_pending,
            # 三段分诊：自动 √（高带）/ 自动 ×（低带）分别计数，人工只需看中间带
            'n_auto_keep': sum(1 for c in _clips if _ai_on and c.get("mark") == "keep"
                               and c.get("mark_source") == "auto"),
            'n_auto_rej': sum(1 for c in _clips if _ai_on and c.get("mark") == "reject"
                              and c.get("mark_source") == "auto"),
            # AI 待定 = 模型有分但落在中间带、且人工尚未判定
            'n_uncertain': sum(1 for c in _clips if _ai_on and not _eff_mark(c)
                               and goal_verifier.triage(c) == 'uncertain'),
            'person_counts': person_counts, 'n_person': n_person,
            'person_colors': _person_color_map(_clips), 'export_hint': _hint,
            'n_total': len(_clips),
            'team_points': _team_points, 'person_points': _person_points,
        }

    def _sync_person_options(st):
        """人物筛选下拉选项：'' = 全部 / 仅已分类 / 各人物（带计数）/ 全局名单其他场次人物。"""
        try:
            _opts = {'': '全部人物'}
            if st['person_counts'] and st['n_person'] < st['n_total']:
                _opts[detection.PERSON_FILTER_CLASSIFIED] = f'仅已分类（{st["n_person"]}）'
            _opts.update({p: f'{p}（{n}）' for p, n in sorted(st['person_counts'].items())})
            for p in state.load_persons():
                if p and p not in _opts:
                    _opts[p] = p
            _cur = hl_person_select.value
            if _cur not in _opts:
                hl_person_select.set_value('')
            hl_person_select.set_options(_opts, value=hl_person_select.value)
        except Exception:
            pass

    def _update_person_local(idx, name):
        """只更新该行的人物 chip + 统计/筛选选项，不整表重建。

        整表重建（700+ 元素、约 200KB 缩略图）是"选定人物"点击卡顿的主因；
        人物变化只影响这一行的 chip 与计数，其余行元素无需销毁重建。
        """
        clips = _cards_clips()
        w = _card_widgets.get(idx)
        if w is not None and 'person' in w and 0 <= idx < len(clips):
            _pc = _person_color_map(clips).get(name) if name else None
            try:
                w['person'].set_text(f'👤 {name}' if name else '👤 分类')
                w['person'].style(
                    f'color: {_pc[0] if _pc else "var(--text-tertiary)"}; '
                    f'border: 1px solid {_pc[0] if _pc else "var(--border-subtle)"}; '
                    f'background: {_pc[1] if _pc else "transparent"}; '
                    'min-height: 0; height: 18px; padding: 0 6px; '
                    'flex: 0 1 auto; max-width: 88px; overflow: hidden; '
                    'text-overflow: ellipsis; white-space: nowrap; '
                    'position: relative; z-index: 2;')
            except Exception:
                pass
        st = _stats_payload()
        _fill_stat_row(st)
        _sync_person_options(st)
        _sync_inspector()

    def _update_points_local(idx, pts):
        """只更新该行的得分徽标 + 统计，不整表重建。"""
        w = _card_widgets.get(idx)
        if w is not None and 'pts' in w:
            try:
                if pts:
                    w['pts'].set_text(f'{int(pts)}分')
                    w['pts'].classes(remove='hidden')
                else:
                    w['pts'].set_text('')
                    w['pts'].classes(add='hidden')
            except Exception:
                pass
        _fill_stat_row()
        _sync_inspector()

    def _fill_stat_row(st=None):
        """重填左侧统计行 + 计数/筛选 chips + 顶栏「待审」胶囊。

        标记后只重填这些元素、不重建整张列表 —— 就是这个函数让方案 A 成立。
        行元素本身固定（_stats_row_holder），clear 后重填不会打乱它与行列表的顺序。
        """
        if st is None:
            st = _stats_payload()
        row = _stats_row_holder['row']
        if row is not None:
            row.clear()
            with row:
                ui.label(f'√ {st["n_keep"]}' + (f'（AI {st["n_auto_keep"]}）' if st["n_auto_keep"] else '')
                         ).classes('text-[10.5px] font-bold').style('color: var(--ok-soft)')
                ui.label(f'× {st["n_reject"]}' + (f'（AI {st["n_auto_rej"]}）' if st["n_auto_rej"] else '')
                         ).classes('text-[10.5px] font-bold').style('color: var(--err)')
                ui.label(f'待确认 {st["n_pending"]}' if st["n_pending"] else '全部已判定').classes(
                    'text-[10.5px] font-bold' if st["n_pending"] else 'text-[10.5px]').style(
                    'color: var(--warn-soft)' if st["n_pending"] else 'color: var(--text-secondary)')
                for p, n in sorted(st['person_counts'].items()):
                    _c = st['person_colors'].get(p, _PERSON_PALETTE[0])
                    _pp = st['person_points'].get(p) or 0
                    ui.label(f'👤 {p}×{n}' + (f'·{_pp}分' if _pp else '')).classes(
                        'text-[10px] font-bold rounded-full px-1.5 py-0.5').style(
                        f'color: {_c[0]}; background: {_c[1]}; border: 1px solid {_c[0]}')
                if st['team_points']:
                    ui.label(f'球队 {st["team_points"]} 分').classes(
                        'text-[10.5px] font-bold').style('color: var(--accent)')
                ui.label(st['export_hint']).classes('text-[10px] ml-auto').style(
                    'color: var(--text-secondary)')
        try:
            list_count_label.set_text(f'共 {st["n_total"]} · 已标 {st["n_keep"] + st["n_reject"]}')
            queue_progress.set_value((st['n_keep'] + st['n_reject']) / max(1, st['n_total']))
            chip_pending.set_text(f'待审 {st["n_pending"]}')
            chip_kept.set_text(f'保留 {st["n_keep"]}')
            chip_rej.set_text(f'误报 {st["n_reject"]}')
            chip_uncertain.set_text(f'AI 待定 {st.get("n_uncertain", 0)}')
            pending_pill.set_text(f'待审 {st["n_pending"]}')
            _style_chips()
        except Exception:
            pass  # 页面已销毁：只影响显示，不影响落盘

    def _apply_mark_local(i, mark, sync_inspector=True):
        """方案 A/B：只把第 i 行切到 mark 外观 + 重填统计行，不碰其它行。

        sync_inspector=False 用于乐观更新：检查器整块重建（clear + 数十个元素）
        是点击手感的主要开销，打完标落盘回来再重建一次即可。
        """
        w = _card_widgets.get(i)
        if w is not None:
            try:
                w['card'].style(_card_style(mark, _list_sel["idx"] == i))
                w['keep'].style(_mark_btn_style(mark == 'keep', 'keep') +
                                '; min-height: 0; width: 24px; height: 24px; padding: 0;')
                w['rej'].style(_mark_btn_style(mark == 'reject', 'reject') +
                               '; min-height: 0; width: 24px; height: 24px; padding: 0;')
            except Exception:
                pass  # 页面已销毁等：样式更新失败不影响落盘，下次重建会纠正
        _fill_stat_row()
        if sync_inspector:
            _sync_inspector()

    # ---------- 顶栏 / 筛选 / 检查器 / 时间轴 / 抽屉 辅助 ----------
    def _fmt_ts(ts):
        try:
            _v = float(ts)
        except (TypeError, ValueError):
            return '—'
        _v = max(_v, 0.0)
        _m, _s = divmod(_v, 60)
        return f'{int(_m)}:{_s:04.1f}'

    def _fmt_duration(sec):
        try:
            _v = int(float(sec))
        except (TypeError, ValueError):
            return '—'
        _h, _r = divmod(_v, 3600)
        _m, _s = divmod(_r, 60)
        return f'{_h}:{_m:02d}:{_s:02d}' if _h else f'{_m}:{_s:02d}'

    def _parse_video_label(video_path):
        """从文件名推断「日期 / 节次」，用于顶栏与历史行。"""
        _stem = os.path.splitext(os.path.basename(str(video_path or '')))[0]
        _date = ''
        _m = re.search(r'(20\d{2})[.\-_]([0-1]\d)[.\-_]([0-3]\d)', _stem)
        if _m:
            _date = f'{_m.group(1)}.{_m.group(2)}.{_m.group(3)}'
        _section = ''
        _m2 = re.search(r'(\d+)\s*(?:st|nd|rd|th)', _stem, re.IGNORECASE)
        if _m2:
            _section = f'第 {int(_m2.group(1))} 节'
        else:
            _m3 = re.search(r'第\s*(\d+)\s*节', _stem)
            if _m3:
                _section = f'第 {_m3.group(1)} 节'
        return (_date or _stem or '—'), _section

    def _update_topbar_meta():
        _vp = state.video_state.get('path')
        if not _vp:
            file_title.set_text('未加载视频')
            file_sub.set_text('选择视频或文件夹')
            meta_duration.set_text('—')
            meta_res.set_text('—')
            meta_fps.set_text('—')
            return
        _date, _section = _parse_video_label(_vp)
        file_title.set_text(os.path.basename(_vp))
        file_sub.set_text(' · '.join(x for x in (_date, _section) if x) or '单视频')
        _total = int(state.video_state.get('total') or 0)
        _fps = float(state.video_state.get('fps') or 0.0)
        meta_duration.set_text(_fmt_duration(_total / _fps) if _total and _fps else '—')
        _w = int(state.video_state.get('width') or 0)
        _h = int(state.video_state.get('height') or 0)
        meta_res.set_text(f'{_w}×{_h}' if _w and _h else '—')
        meta_fps.set_text(f'{_fps:g} fps' if _fps else '—')

    def _nudge_frame(delta):
        """−1 / +1 帧：只在已加载多帧视频时生效（复用帧滑块的既有跳转逻辑）。"""
        _total = int(state.video_state.get('total') or 0)
        if _total <= 1:
            return
        _idx = int(state.video_state.get('current_frame') or 0) + int(delta)
        frame_slider.set_value(max(0, min(_idx, _total - 1)))

    def _set_drawer(open_):
        _drawer_state["open"] = bool(open_)
        if open_:
            params_drawer.classes(add='open')
        else:
            params_drawer.classes(remove='open')

    def _sel_idx():
        _i = _list_sel["idx"]
        return _i if isinstance(_i, int) else -1

    def _active_view_key():
        return (_cards_video.get('path') or state.video_state.get('path'), id(_cards_clips()))

    def _clip_visible(clip):
        """左栏筛选（全部/待判定/AI 待定/AI通过/已标×）+ 时间码搜索；只影响显示。"""
        _mode = _list_filter["mode"]
        _mark = _eff_mark(clip)
        if _mode == 'pending' and _mark:
            return False
        if _mode == 'uncertain':
            # 只留「模型看过但拿不准、人工也还没判」的片段：三类分诊里唯一需要人看的带
            if _mark or goal_verifier.triage(clip) != 'uncertain':
                return False
        if _mode == 'rejected' and _mark != 'reject':
            return False
        if _mode == 'kept' and _mark != 'keep':
            return False
        if _mode == 'ai-ok' and not clip.get("auto"):
            return False
        _q = _list_filter.get("q") or ''
        if _q:
            _ts = clip.get("ts")
            if (_q.lower() not in _fmt_ts(_ts).lower()
                    and _q not in f'{float(_ts or 0):.3f}'):
                return False
        return True

    def _style_chips():
        _mode = _list_filter["mode"]
        for _btn, _m in ((chip_all, 'all'), (chip_pending, 'pending'),
                         (chip_kept, 'kept'),
                         (chip_uncertain, 'uncertain'),
                         (chip_ai, 'ai-ok'), (chip_rej, 'rejected')):
            try:
                _btn.style(_chip_style(_mode == _m))
                _btn.classes(add='filter-active' if _mode == _m else '',
                             remove='' if _mode == _m else 'filter-active')
            except Exception:
                pass

    def _set_filter(mode):
        _list_filter["mode"] = mode
        _cards_video["pending_only"] = (mode == 'pending')
        _refresh_result_cards_soon()

    def _on_filter_search(value):
        _q = (value or '').strip()
        if _q == _list_filter["q"]:
            return
        _list_filter["q"] = _q
        _refresh_result_cards_soon()

    def _reset_list_filter():
        """切换场次后重置左栏筛选/搜索，避免上一场的筛选条件把新场片段全部隐藏。"""
        _list_filter["mode"] = "all"
        _list_filter["q"] = ""
        _cards_video["pending_only"] = False
        try:
            if filter_input.value:
                filter_input.set_value('')
        except Exception:
            pass
        _style_chips()

    def _ai_badge_info(clip):
        """AI 徽章：返回 (text, style, tooltip) 或 None（无分数时不显示）。

        注意不判 `is_enabled()`：那个开关只决定「检测时要不要多跑一步复核」，
        已经算出来的分数属于既成事实，关掉开关也必须照常显示（否则历史场次的
        分数会整批消失，看起来像数据丢了）。
        """
        if clip.get("source") == "manual":
            return ('手动',
                    'color: var(--info-soft); border: 1px solid var(--info-border); '
                    'background: var(--info-weak)',
                    '人工插入的进球（检测漏检补录）')
        _score = clip.get("verify_score")
        if _score is None:
            _score = clip.get("score")
        if _score is None:
            return None
        _raw = clip.get("score")
        _shift = clip.get("calib_shift")
        _note = ''
        if (isinstance(_shift, (int, float)) and abs(_shift) > 1e-9
                and isinstance(_raw, (int, float))):
            _note = f'（原始分 {_raw:.3f}，本场校准平移 {_shift:+.3f}）'
        _hi = goal_verifier.auto_threshold()
        _lo = goal_verifier.reject_threshold()
        if clip.get("auto"):
            return (f'AI ✓ {_score:.2f}',
                    'color: var(--ok-soft); border: 1px solid var(--ok-border); '
                    'background: var(--ok-weak)',
                    f'四臂集成分 {_score:.3f} ≥ {_hi:.2f} → 自动确认，人工可直接跳过{_note}')
        if clip.get("auto_reject"):
            return (f'AI × {_score:.2f}',
                    'color: var(--err); border: 1px solid var(--err-border); '
                    'background: var(--err-weak)',
                    f'四臂集成分 {_score:.3f} < {_lo:.2f} → 模型判为误报，人工可直接跳过{_note}')
        return (f'AI ? {_score:.2f}',
                'color: var(--warn-soft); border: 1px solid var(--warn-border); '
                'background: var(--warn-weak)',
                f'四臂集成分 {_score:.3f} 落在 {_lo:.2f}–{_hi:.2f} 之间 → 中间带，需人工确认{_note}')

    def _select_row(idx, defer_inspector=False):
        """更新行选中态（只改上一行与当前行样式）并刷新检查器。

        defer_inspector=True 时把检查器重建推后（调用方负责在换源/play 之后
        补一次 _sync_inspector）——审核点片段时，整块检查器重建与视频换源
        挤在同一轮事件里会推迟首帧。
        """
        _old = _list_sel["idx"]
        _list_sel["idx"] = idx
        _clips = _cards_clips()
        for _i in {_old, idx}:
            _w = _card_widgets.get(_i)
            if _w is not None and isinstance(_i, int) and 0 <= _i < len(_clips):
                try:
                    _w['card'].style(_card_style(_eff_mark(_clips[_i]), _i == idx))
                except Exception:
                    pass
        if not defer_inspector:
            _sync_inspector()

    def _sync_tab_styles(mode):
        for _name, _btn in _tabs.items():
            try:
                _btn.style(_tab_style(_name == mode))
            except Exception:
                pass

    def _render_timing_card():
        """本场耗时构成（P1-6）：解帧/差分/YOLO 主循环、切片、AI 复核、落盘。"""
        _p = _cards_video.get("path") or state.video_state.get("path")
        sess = state.session_for(_p, create=False) if _p else None
        if not sess:
            return
        t = sess.get("timing") or {}
        rows = [("准备 / 断点恢复", t.get("prepare_sec")),
                ("主循环（解码+差分+YOLO）", t.get("detect_sec")),
                ("切片 + 缩略图", t.get("slice_sec")),
                ("AI 复核", t.get("verify_sec")),
                ("落盘", t.get("persist_sec"))]
        with ui.column().classes('insp-card w-full gap-1'):
            ui.label('本场耗时构成').classes('text-[11px] font-bold tracking-wider').style(
                'color: var(--text-secondary)')
            shown = False
            for _name, _val in rows:
                if not _val:
                    continue
                shown = True
                with ui.row().classes('kv-row w-full'):
                    ui.label(_name)
                    ui.label(f'{_val:.0f}s').classes('font-mono').style('color: var(--text-primary)')
            if not shown:
                ui.label('本次尚未记录（旧历史或刚开始）').classes('cfg-hint')
            _vs = sess.get("verify_state") or "idle"
            _vmsg = sess.get("verify_msg") or ""
            if _vs != "idle" or _vmsg:
                _vname = {"queued": "复核排队中", "running": "复核进行中",
                          "done": "复核完成", "cancelled": "复核已取消",
                          "failed": "复核失败"}.get(_vs, "复核")
                with ui.row().classes('kv-row w-full'):
                    ui.label('AI 复核')
                    ui.label(f'{_vname}{(" · " + _vmsg) if _vmsg else ""}').style(
                        'color: var(--text-primary); font-size: 11px;')

    def _render_review_evidence(clip, idx):
        evidence_body.clear()
        with evidence_body:
            _arms = [('集成分', clip.get('score'), 'var(--accent)'),
                     ('LGBM', clip.get('score_lgbm'), 'var(--info)'),
                     ('斑块 B', clip.get('score_b'), 'var(--ok-soft)'),
                     ('流速 flow', clip.get('score_flow'), 'var(--accent-cool)'),
                     ('网兜 VM', clip.get('score_vm'), 'var(--warn-soft)')]
            _valid = [(name, val, color) for name, val, color in _arms if val is not None]
            if _valid:
                with ui.column().classes('insp-card w-full gap-2'):
                    ui.label('模型置信度').classes('font-bold')
                    for name, val, color in _valid:
                        try:
                            pct = max(0.0, min(1.0, float(val)))
                        except (TypeError, ValueError):
                            continue
                        with ui.row().classes('w-full items-center gap-3'):
                            ui.label(name).classes('w-24 text-sm')
                            with ui.element('div').classes('bar-track flex-1'):
                                ui.element('div').classes('bar-fill').style(
                                    f'width:{pct * 100:.0f}%;background:{color}')
                            ui.label(f'{pct:.3f}').classes('font-mono text-sm')
            facts = [('轨迹拟合残差', clip.get('traj_fit_rmse')),
                     ('落点偏离筐心', clip.get('traj_off_q')),
                     ('落点在筐口内', clip.get('traj_in_q')),
                     ('网区三带动向', {'tmb': '上→中→下', 'bmt': '下→中→上',
                                      'mixed': '不规则'}.get(clip.get('net_seq'), clip.get('net_seq')))]
            facts = [(name, value) for name, value in facts if value is not None]
            if facts:
                with ui.column().classes('insp-card w-full gap-1'):
                    ui.label('视觉证据').classes('font-bold')
                    for name, value in facts:
                        with ui.row().classes('kv-row w-full'):
                            ui.label(name)
                            ui.label(str(value)).classes('font-mono')
            _tc = _fmt_ts(clip.get('ts'))
            with ui.column().classes('insp-card w-full gap-1'):
                ui.label('片段信息').classes('font-bold')
                for name, value in [('片段序号', f'#{idx + 1}'), ('时间码', _tc),
                                    ('来源', '手动补录' if clip.get('source') == 'manual' else '自动检测')]:
                    with ui.row().classes('kv-row w-full'):
                        ui.label(name)
                        ui.label(value).classes('font-mono')
            # 本场耗时构成原本在右栏检查器常驻，改成弹窗后挂到这里（否则功能丢失）
            _render_timing_card()

    def _open_evidence():
        idx = _list_sel.get('idx')
        clips = _cards_clips()
        if isinstance(idx, int) and 0 <= idx < len(clips):
            _render_review_evidence(clips[idx], idx)
            evidence_dialog.open()

    def _navigate_clip(delta):
        clips = _cards_clips()
        visible = [i for i, clip in enumerate(clips) if _clip_visible(clip)]
        if not visible:
            return
        current = _list_sel.get('idx')
        pos = visible.index(current) if current in visible else 0
        target = visible[(pos + delta) % len(visible)]
        asyncio.create_task(_on_preview_clip(target))

    def _next_visible_after(idx):
        """idx 之后的下一个可见片段（到底回卷）；无可见片段返回 None。"""
        clips = _cards_clips()
        visible = [i for i, clip in enumerate(clips) if _clip_visible(clip)]
        if not visible:
            return None
        later = [i for i in visible if isinstance(idx, int) and i > idx]
        return later[0] if later else visible[0]

    _auto_switch = {"busy": False}

    def _next_review_video(current):
        """批量队列里当前视频之后下一个可审核视频（支持批量运行中/结束后）。"""
        files = list(state.batch_files or [])
        if not files or current not in files:
            return None
        if state.current_task() == 'batch':
            avail = set((state.batch_results or {}).keys())
            if state.batch_current_video:
                avail.add(state.batch_current_video)
            return review_flow.next_batch_video(current, files, available=avail)
        avail = set()
        for f in files:
            if f in (state.batch_results or {}):
                avail.add(f)
                continue
            try:
                if os.path.isfile(state._history_file_for(f)):
                    avail.add(f)
            except Exception:
                pass
        return review_flow.next_batch_video(current, files, available=avail)

    async def _maybe_auto_advance_video(video_path):
        """当前视频审核完，且保留进球的得分、人物两个条件都齐全后切下一个视频。

        只标了得分、只标了人物、或还有待审片段，都不切换。
        """
        if _auto_switch["busy"] or _batch_loading:
            return False
        # 边跑边审时当前识别中的视频片段还在增长，不自动切走
        if state.current_task() == 'batch' and _cards_video["path"] is None:
            return False
        current = (_cards_video["path"] or state.video_state.get('path')
                   or state.batch_current_video)
        if not video_path or current != video_path:
            return False
        if not review_flow.is_video_review_complete(_cards_clips()):
            return False
        nxt = _next_review_video(video_path)
        if not nxt:
            return False
        _auto_switch["busy"] = True
        try:
            ui.notify(f'本场得分与人物已全部确认，自动切换到：{os.path.basename(nxt)}',
                      type='positive', position='top', timeout=2200)
            await _on_batch_load_video(nxt)
            return True
        finally:
            _auto_switch["busy"] = False

    def _review_saving():
        _review_save.update(busy=True, text='正在保存…', error=False)
        try:
            save_label.set_text(_review_save['text'])
            save_label.classes(add='save-pending', remove='save-ok save-error')
        except Exception:
            pass

    def _save_failed(message):
        text = message or ''
        return ('⚠' in text or '失败' in text or '❌' in text
                or '未能写入历史' in text)

    def _review_saved(message):
        failed = _save_failed(message)
        _review_save.update(busy=False, text='保存失败 · 请重试' if failed else '已保存', error=failed)
        try:
            save_label.set_text(_review_save['text'])
            save_label.classes(add='save-error' if failed else 'save-ok',
                               remove='save-pending save-ok save-error')
        except Exception:
            pass

    async def _sync_labels_with_retry(history_path, clips, view_key):
        """落盘失败后的补偿：把内存 clips 的完整标注写回历史，避免界面与磁盘不一致。"""
        from nicegui import run
        for delay in (0.15, 0.35, 0.7):
            await asyncio.sleep(delay)
            if _active_view_key() != view_key:
                return False
            try:
                ok = await run.io_bound(detection.persist_clips_snapshot,
                                        history_path, clips)
            except Exception:
                ok = False
            if ok:
                return True
        return False

    def _sync_inspector():
        idx = _list_sel.get('idx')
        clips = _cards_clips()
        valid = isinstance(idx, int) and 0 <= idx < len(clips)
        for control in (review_reject, score_clear,
                        review_evidence, *score_buttons.values()):
            control.set_enabled(valid)
        visible = [i for i, clip in enumerate(clips) if _clip_visible(clip)]
        review_prev.set_enabled(valid and len(visible) > 1)
        review_next.set_enabled(valid and len(visible) > 1)
        if not valid:
            review_position.set_text('还没有选中片段')
            review_time.set_text('—')
            try:
                insp_tc_label.set_text('—')
            except Exception:
                pass
            review_verdict.set_text('从右侧队列选择片段')
            review_verdict.classes(remove='verdict-keep verdict-reject verdict-ai')
            review_ai_score.classes(add='hidden')
            for button in score_buttons.values():
                button.classes(add='score-idle', remove='score-selected')
            return
        clip = clips[idx]
        mark = _eff_mark(clip)
        review_position.set_text(f'片段 {idx + 1:02d} / {len(clips):02d}')
        _tc = _fmt_ts(clip.get('ts'))
        review_time.set_text(_tc)
        # AI 集成分显示在时间码右侧（复核跑完 / 补跑后立刻可见）
        try:
            _badge = _ai_badge_info(clip)
            if _badge:
                review_ai_score.set_text(_badge[0])
                review_ai_score.style(_badge[1] + '; font-size: 10px; padding: 1px 6px;'
                                      ' border-radius: 5px; flex: 0 0 auto;')
                review_ai_score.classes(remove='hidden')
                review_ai_score.tooltip(_badge[2])
            else:
                review_ai_score.classes(add='hidden')
        except Exception:
            pass
        try:
            insp_tc_label.set_text(_tc)
        except Exception:
            pass
        if mark == 'keep':
            verdict = '✓ 已确认进球'
            review_verdict.classes(remove='verdict-reject verdict-ai', add='verdict-keep')
        elif mark == 'reject':
            verdict = '× 已标记误报'
            review_verdict.classes(remove='verdict-keep verdict-ai', add='verdict-reject')
        elif clip.get('auto'):
            verdict = 'AI 建议保留 · 等待人工确认'
            review_verdict.classes(remove='verdict-keep verdict-reject', add='verdict-ai')
        elif clip.get('auto_reject'):
            verdict = 'AI 建议误报 · 等待人工确认'
            review_verdict.classes(remove='verdict-keep verdict-reject', add='verdict-ai')
        else:
            verdict = '待人工审核'
            review_verdict.classes(remove='verdict-keep verdict-reject verdict-ai')
        review_verdict.set_text(verdict)
        try:
            for pts, button in score_buttons.items():
                active = int(clip.get('points') or 0) == pts
                button.classes(add='score-selected' if active else 'score-idle',
                               remove='score-idle' if active else 'score-selected')
        except Exception:
            pass
        try:
            _state = _review_save
            save_label.set_text(_state['text'])
            save_label.classes(add='save-error' if _state['error'] else 'save-ok',
                               remove='save-ok' if _state['error'] else 'save-error')
        except Exception:
            pass

    async def _footer_cancel():
        """取消当前任务（「取消」按钮的唯一出口）。

        必须给反馈：旧实现只在 current_task 为 detect/batch 时静默分派，
        切片阶段、集锦生成、AI 复核、或任务刚启动（1s 双击保护）时点击
        完全没反应，看起来像按钮坏了。
        """
        _cur = state.current_task()
        if _cur in ('batch', 'detect'):
            await (_on_batch_run() if _cur == 'batch' else _on_detect())
            if state.cancel_event.is_set():
                _set_status('正在取消：已停止投递新片段，运行中的片段结束后停止', 'info')
            else:
                _set_status('任务刚启动（1 秒双击保护），请稍后再点取消', 'info')
            return
        if state.live_progress.get('hl') is not None:
            state.hl_cancel_event.set()
            _set_status('正在取消集锦生成…', 'info')
            return
        if state.live_progress.get('verify') is not None:
            state.verify_cancel_event.set()
            _set_status('正在取消 AI 复核…', 'info')
            return
        _set_status('当前没有可取消的任务', 'info')

    async def _on_backfill_verify(only_current=False):
        """补跑 AI 复核。

        only_current=True：只重跑当前预览的这一球（不动其它片段）；
        False：给本场还没有分数的片段补跑（整场补跑，入口在「AI 详情」里）。
        """
        from nicegui import run
        vp = _cards_video.get('path') or state.video_state.get('path')
        clips = _cards_clips()
        if not vp or not clips:
            _set_status('请先加载场次（有进球片段）后再补跑 AI 复核', 'info')
            return
        only_ts = None
        if only_current:
            idx = _list_sel.get('idx')
            if not isinstance(idx, int) or not (0 <= idx < len(clips)):
                _set_status('先选中一个片段，再补本球分数', 'info')
                return
            _cur = clips[idx]
            _s = _cur.get('verify_score') if _cur.get('verify_score') is not None else _cur.get('score')
            if _s is not None:
                _set_status(f'本球已有 AI 分数 {float(_s):.2f}，无需重跑', 'info')
                return
            missing = [_cur]
            only_ts = float(_cur.get('ts') or 0)
        else:
            missing = [c for c in clips if 'score' not in c]
            if not missing:
                _set_status('本场片段都已有 AI 分数，无需补跑', 'info')
                return
        token = _try_acquire('verify')
        if not token:
            return
        _eta_min = max(1, int(round(len(missing) * 6.5 / 60)))
        # 先把进度槽点亮：A 臂首批回调可能要几十秒，期间「取消」必须能命中。
        # 模型在进程内常驻（goal_verifier 的分臂缓存在首次复核后不再重载），
        # 热态单球约 6~8 秒；只有进程刚启动后的第一次要额外等模型加载。
        try:
            state.set_live('verify', 0, 'AI 复核：A 臂逐帧提特征（热态约 7 秒，首次含模型加载）…')
        except Exception:
            pass
        if only_current:
            _set_status('补跑本球 AI 复核（约 10 秒）…', 'busy')
        else:
            _set_status(f'补跑 AI 复核：{len(missing)} 个片段缺分数，预计约 {_eta_min} 分钟…', 'busy')

        def _prog(frac, msg):
            try:
                state.set_live('verify', frac, msg)
            except Exception:
                pass

        try:
            msg, ok = await run.io_bound(
                detection.run_verify, vp, progress_callback=_prog,
                task_token=token, only_missing=True, only_ts=only_ts, force=True)
        except Exception as _e:
            state.release_task(token)  # io_bound 未启动/启动即异常时后台 finally 不会执行
            _set_status(f'❌ 补跑 AI 复核异常: {_e}', 'err')
            return
        _set_status(msg, 'ok' if ok else 'err')
        _refresh_result_cards()

    def _open_output_dir():
        try:
            os.makedirs(state.DEMO_OUTPUT_DIR, exist_ok=True)
            os.startfile(state.DEMO_OUTPUT_DIR)
            _set_status(f'已打开输出目录: {state.DEMO_OUTPUT_DIR}', 'info')
        except Exception as _e:
            _set_status(f'打开输出目录失败: {_e}', 'err')

    def _set_func_collapsed(collapsed: bool):
        """占用状态记录（新布局中功能区已移入参数抽屉，不再折叠）。"""
        _func_state["collapsed"] = collapsed

    def _refresh_result_cards():
        """刷新结果行列表。

        数据源：_cards_video 非空 → 批量快照（流水线确认模式）；
                否则 → 全局 last_goal_clips（单视频/批量最后结果）。
        """
        result_container.clear()
        _card_widgets.clear()  # 方案A：局部更新注册表随整列表一起重建
        _thumb_pending.clear()  # 旧元素随列表一起销毁，不再补图
        vp = _cards_video["path"]
        clips = _cards_clips()
        try:
            _sync_workspace_mode(_right_pane['mode'])
        except Exception:
            pass
        if not clips:
            with result_container:
                with ui.column().classes('empty-state w-full'):
                    if vp is not None:
                        ui.icon('movie_filter').classes('text-2xl').style(
                            'color: var(--text-tertiary)')
                        ui.label(f'当前查看: {os.path.basename(vp)}').classes(
                            'empty-title').style('color: var(--accent)')
                        ui.label('该场次暂无片段：可能未识别、识别被取消，或全部片段已删除').classes(
                            'empty-hint')
                    else:
                        ui.icon('sports_basketball').classes('text-2xl').style(
                            'color: var(--text-tertiary)')
                        ui.label('还没有进球结果').classes('empty-title')
                        ui.label('加载视频 → 在画面上框住篮筐+篮网 → 开始识别').classes(
                            'empty-hint')
            export_row.classes(add='hidden')  # 无结果时隐藏导出按钮
            _list_sel["idx"] = None
            _fill_stat_row(_stats_payload())
            _update_topbar_meta()
            _sync_inspector()
            return
        export_row.classes(remove='hidden')  # 有结果时显示导出按钮
        # 补录行与集锦行同一可见性口径：有片段就该能补录。
        # 旧实现只在加载/切面板时同步，刷新后自动恢复的场次会一直藏着补录行
        _sync_insert_row()
        st = _stats_payload()
        _sync_person_options(st)
        # 选中态：当前选中行不在可见集合里时，落到第一行
        _visible = [i for i, c in enumerate(clips) if _clip_visible(c)]
        if _list_sel["idx"] not in _visible:
            _list_sel["idx"] = _visible[0] if _visible else None
        _sel = _list_sel["idx"]
        with result_container:
            if vp is not None:
                ui.label(f'当前查看: {os.path.basename(vp)}').classes(
                    'text-[11px] font-bold w-full pb-1').style('color: var(--accent)')
        for i, clip in enumerate(clips):
            # 筛选（全部/待判定/AI通过/已标×）与时间码搜索；只影响显示
            if not _clip_visible(clip):
                continue
            ts = float(clip["ts"])
            mark = _eff_mark(clip)
            _badge = _ai_badge_info(clip)
            person = clip.get("person")
            _pc = st['person_colors'].get(person) if person else None
            with result_container:
                # 行式布局（约 34px）：46×26 缩略图 + 时间码 + 徽章 + 人物 + ✓/✕
                _card = ui.row().classes(
                    'clip-row w-full items-center gap-1.5 cursor-pointer').style(
                    _card_style(mark, i == _sel)).tooltip('点击预览该球')
                with _card:
                    # 整行点击层：点缩略图、时间码、徽章区或空白都触发预览（见 .clip-row .row-hit）
                    ui.element('div').classes('row-hit').on(
                        'click', lambda e, idx=i: _on_preview_clip(idx))
                    _thumb = ui.element('div').classes('clip-thumb').style(
                        'width: 72px; height: 44px; border-radius: 7px; flex: 0 0 72px; '
                        'overflow: hidden; position: relative; cursor: pointer; '
                        'background: linear-gradient(160deg, #243043, #141b26); '
                        'border: 1px solid var(--border-subtle);')
                    _thumb.on('click', lambda e, idx=i: _on_preview_clip(idx))
                    _cpath = clip.get("path")
                    _curi = _thumb_uri(_cpath) if _cpath else None
                    with _thumb:
                        _thumb_img = ui.image(_curi or _BLANK_IMG).props('fit=cover').style(
                            'width: 100%; height: 100%; display: block;')
                        ui.label('▶').classes('clip-play')
                        ui.label(f'{i + 1}').classes('text-[8px] font-mono').style(
                            'position: absolute; right: 3px; bottom: 1px; '
                            'color: #fff; opacity: 0.75; z-index: 2;')
                    if _cpath and not _curi:
                        _thumb_pending.append((_thumb_img, _cpath))
                    # 内容单行排布：旧实现时间码独占一行、徽章/人物另起一行，
                    # 时间码右侧会留下大半行宽的横向空白
                    with ui.column().classes('clip-meta min-w-0 flex-1 gap-1'):
                        with ui.row().classes('clip-heading w-full items-center gap-2 flex-nowrap'):
                            _tlabel = ui.label(_fmt_ts(ts)).classes(
                                'font-bold font-mono shrink-0').style(
                                'color: var(--text-primary); cursor: pointer; line-height: 1.2;')
                            _tlabel.on('click', lambda e, idx=i: _on_preview_clip(idx))
                            if _badge is not None:
                                ui.label(_badge[0]).classes(
                                    'text-[10px] px-1 rounded-full font-bold shrink-0'
                                ).style(_badge[1]).tooltip(_badge[2])
                        with ui.row().classes('clip-subline w-full items-center gap-2 flex-nowrap'):
                            _person_btn = ui.button(
                                (f'👤 {person}' if person else '👤 分类'),
                                on_click=lambda e, idx=i: _on_person_clip(idx)
                                ).props('flat dense no-caps').classes(
                                'text-[10px] rounded-full px-1 py-0 min-h-0 min-w-0').style(
                                f'color: {_pc[0] if _pc else "var(--text-tertiary)"}; '
                                f'border: 1px solid {_pc[0] if _pc else "var(--border-subtle)"}; '
                                f'background: {_pc[1] if _pc else "transparent"}; '
                                'min-height: 0; height: 18px; padding: 0 6px; '
                                'flex: 0 1 auto; max-width: 88px; overflow: hidden; '
                                'text-overflow: ellipsis; white-space: nowrap; '
                                'position: relative; z-index: 2;')
                            _pts_lbl = ui.label(
                                f'{int(clip.get("points") or 0)} 分' if clip.get("points") else ''
                            ).classes('text-[11px] font-bold shrink-0').style(
                            'color: var(--accent); position: relative; z-index: 2;')
                            if not clip.get("points"):
                                _pts_lbl.classes(add='hidden')
                    # ✓/✕ 与缩略图同一行（旧实现是 card 的兄弟节点 → 每个进球
                    # 多占一整行按钮高度，列表看起来大片空白）
                    with ui.row().classes('items-center gap-0.5 shrink-0 row-actions ml-auto'):
                        # 单段导出（三栏工作台重构时漏接了该按钮，后端 export_single_clip_hq 一直在）
                        ui.button('⬇', on_click=lambda e, idx=i: _on_export_clip(idx)).props(
                            'flat dense no-caps').classes('text-[11px]').style(
                            'color: var(--text-tertiary); min-height: 0; width: 20px; '
                            'height: 22px; padding: 0;').tooltip('导出该球片段（集锦规格）')
                        _keep_btn = ui.button(
                            '✓', on_click=lambda e, idx=i: _on_mark_clip(idx, 'mark_keep')
                        ).props('flat dense no-caps').classes('text-[11px]').style(
                            _mark_btn_style(mark == 'keep', 'keep') +
                            '; min-height: 0; width: 22px; height: 22px; padding: 0;')
                        _rej_btn = ui.button(
                            '✕', on_click=lambda e, idx=i: _on_mark_clip(idx, 'mark_reject')
                        ).props('flat dense no-caps').classes('text-[11px]').style(
                            _mark_btn_style(mark == 'reject', 'reject') +
                            '; min-height: 0; width: 22px; height: 22px; padding: 0;')
            # 方案A：登记本行可被局部更新的 3 个元素（未登记则退回整列表重建）
            _card_widgets[i] = {'card': _card, 'keep': _keep_btn, 'rej': _rej_btn,
                                'person': _person_btn, 'pts': _pts_lbl}

        _fill_stat_row(st)
        _update_topbar_meta()
        _sync_inspector()

    async def _on_preview_clip(idx):
        # 全局模式下有任务运行时拒绝：检测线程可能正在 clear/extend clips，
        # 与本地取片段的时机竞态（快照模式只读快照，安全）。
        # 例外：单视频/批量检测进行中允许播放——P1 实时出片时片段列表只追加不重建，
        # 已落盘的片段可以安全预览（否则「边跑边审」根本点不开）
        if _cards_video["path"] is None:
            if not _is_live_review() and _refuse_if_busy():
                return
        vp = _cards_video["path"]
        _clips = _cards_clips()
        if not isinstance(idx, int) or not (0 <= idx < len(_clips)):
            return
        history_path = vp or state.video_state.get('path')
        _clip = _clips[idx]
        path = _clip.get("path")
        # 检查器重建推迟到 play 之后（审核时同一轮里重建整块判定卡会推迟首帧）
        _select_row(idx, defer_inspector=True)
        if not (path and os.path.exists(path)):
            # N11：片段可能已被缓存驱逐/7 天清理删掉——此时若照旧显示"▶ 正在预览"，
            # 用户会以为播放器坏了
            _sync_inspector()
            _set_status('片段已失效，请重新检测/加载', 'info')
            return
        _was_result = (_right_pane["mode"] == 'result')
        if _result_src["path"] != path:
            # 换源会注销旧媒体路由并重建浏览器解码管线：先暂停释放旧解码器，
            # 否则新旧两条解码管线短时并存，首帧/前几秒最容易掉帧
            try:
                result_video_el.run_method('pause')
            except Exception:
                pass
            result_video_el.set_source(path)
            _result_src["path"] = path
        _show_right_pane('result')
        # 自动播放（同路径时直接 play：已播完会按规范从头开始，无需重新换源）；
        # 从其它面板切进结果页时 _show_right_pane 已负责起播，避免重复下发
        if _was_result:
            _play_result_video_when_ready()
        # 播放已下发，再用一次性 timer 重建检查器（让出本轮事件循环）
        # Keyboard and next/previous navigation run in their own asyncio task.
        # Give the deferred UI update a page slot in those paths as well.
        with app_shell:
            ui.timer(0, _sync_inspector, once=True)
        _note = ''
        if (_clip.get("mark") in ("keep", "reject")
                and _clip.get("mark_source") == "auto"):
            # 「预览即人工复核」要重写整份历史（数百 ms）：先播再丢后台落盘，
            # 旧实现是 await 完了才换源，点片段到出画面白白多等一次磁盘写
            _note = (' | 已记为人工复核（√）' if _clip["mark"] == "keep"
                     else ' | 已记为人工复核（×）')
            from nicegui import run
            asyncio.create_task(
                run.io_bound(detection.clip_action, "preview", idx, video_path=vp,
                             clips_override=_clips, history_path=history_path))
        _set_status(f'▶ 正在预览第 {idx + 1} 个片段{_note}', 'info')

    def _on_export_clip(idx):
        if not isinstance(idx, int) or not (0 <= idx < len(_cards_clips())):
            return
        # 全局模式下有任务运行时拒绝（与 √/× 同一规则：导出也要切源视频，
        # 与检测/批量线程共写同一源，避免竞态）
        if _cards_video["path"] is None and _refuse_if_busy():
            return
        # 单球导出现场走 ffmpeg（hq 质量 + 集锦前后时长），避免 io_bound 同步阻塞
        import asyncio
        # slot 必须在这里取走：create_task 起的是**新的 asyncio 任务**，而 NiceGUI 的
        # slot 栈按 task id 存（nicegui/slot.py: Slot.stacks），新任务的栈是空的。
        # 后台上再调 ui.download（内部要 context.client → slot.parent.client）就会抛
        # 「The current slot cannot be determined because the slot stack for this task
        # is empty」，表现就是「点了导出没反应」——而片段其实已经切好了。
        # 事件处理器里栈是有的（nicegui/events.py: handle_event 用 `with parent_slot:`
        # 执行处理器），所以此处捕获它、在任务里显式进入，与 NiceGUI 自己的
        # _await_and_handle_in_context 同一做法。
        from nicegui import context
        # video_path 在点击时就取定：任务里再读 _cards_video 可能已被用户切到别的一场，
        # 会导出错视频
        asyncio.create_task(_run_export_clip(idx, _cards_video["path"], context.slot))

    async def _run_export_clip(idx, video_path, slot):
        # 导出小锁：连点/并发导出共用 nvenc 配额，逐球排队更稳
        # （模块级：同一进程内所有标签页共用一把，见 _EXPORT_CLIP_BUSY 定义处）
        if _EXPORT_CLIP_BUSY["on"]:
            _set_status('正在导出上一球，请稍候...', 'busy')
            return
        _EXPORT_CLIP_BUSY["on"] = True
        _set_status('正在按集锦规格导出该球...', 'busy')
        try:
            from nicegui import run
            path, status = await run.io_bound(
                detection.export_single_clip_hq, idx,
                video_path=video_path,
                pre_roll=int(hl_pre_roll.value), post_roll=int(hl_post_roll.value))
        except Exception as _e:
            import traceback
            path, status = None, f"❌ 单球导出异常: {_e}\n{traceback.format_exc()}"
        finally:
            _EXPORT_CLIP_BUSY["on"] = False
        with slot:                       # 进 slot 后才能调依赖 client 的 UI API
            if path and os.path.exists(path):
                ui.download(path)
        _set_status(status, 'ok' if path and os.path.exists(path) else 'err')

    async def _on_mark_clip(idx, action):
        # 快照模式随时可标（只改快照 dict）；全局模式有任务运行时拒绝（会与检测线程冲突）
        # 例外：单视频/批量检测进行中照样可标（P1 边跑边审）——片段列表只追加不重建，
        # 标注先落内存，历史在收尾时由 detection._flush_pending_labels 补写；
        # 加载/集锦仍拒绝。
        if _cards_video["path"] is None:
            if not _is_live_review() and _refuse_if_busy():
                return
        vp = _cards_video["path"]  # 取值在 await 之前：本次操作对象不该被后续状态变化改掉
        _clips = _cards_clips()
        if not isinstance(idx, int) or not (0 <= idx < len(_clips)):
            return
        view_key = _active_view_key()
        history_path = vp or state.video_state.get('path')
        _target = 'keep' if action == 'mark_keep' else 'reject'
        # 方案B：乐观更新 —— 点击瞬间先本地切样式，不等落盘（落盘要重写整份历史，数百 ms）。
        # toggle 语义与 detection.clip_action 对齐：基准是**屏幕上显示的**标记（_eff_mark），
        # 而不是 clip["mark"] 原值 —— 否则 AI 关闭时第一次点击只会把那个看不见的 auto
        # 标记取消掉，屏幕上毫无变化，用户以为没点上（实测：某场 88 个片段里 49 个
        # 带 auto 的 ×，即 56% 的卡片要连点两下才有反应）。
        _apply_mark_local(idx, None if _eff_mark(_clips[idx]) == _target else _target,
                          sync_inspector=False)
        _review_saving()
        from nicegui import run
        # M12：√/× 除了改标记，还要把整份历史标签写回磁盘（全量读改写；
        # 多标签间还被 _history_io_lock 串行化）——留在事件循环里会让所有页面卡顿
        _, status = await run.io_bound(detection.clip_action, action, idx, video_path=vp,
                                       clips_override=_clips, history_path=history_path)
        _save_ok = not _save_failed(status)
        if not _save_ok:
            _save_ok = await _sync_labels_with_retry(history_path, _clips, view_key)
            if _save_ok:
                status = status.split('（')[0] + '（已自动重试保存）'
        if _active_view_key() != view_key:
            return
        # 落盘返回后按真实值对齐（越界/异常/被拒时把乐观样式改回来）
        _mark_now = _eff_mark(_clips[idx])
        _apply_mark_local(idx, _mark_now)
        # 方案A：正常路径不再整列表重建。只有当前筛选（待判定 / AI通过 / 已标×）
        # 下这一行必须消失时，才单独删掉它（不重建 → 其它行的元素不被销毁 →
        # 后续点击不会丢）
        if _list_filter["mode"] != 'all' and not _clip_visible(_clips[idx]):
            _w = _card_widgets.pop(idx, None)
            if _w is not None:
                try:
                    _w['card'].delete()
                except Exception:
                    _refresh_result_cards_soon()
            if _list_sel["idx"] == idx:
                _list_sel["idx"] = None
                _sync_inspector()
        _set_status(status, 'info')
        _review_saved(status)
        # 打标是操作确认类反馈：再给一个短 toast，底栏文字不抢眼
        _ok = _save_ok
        if not _ok:
            ui.notify('标记未能写入历史，请勿刷新页面；再点一次或可自动补写', type='negative')
        _toast(status, 'ok' if _ok else 'err')
        # 误报落盘后自动跳下一条（人工审核的主流节奏：连续判 ×）。
        # 目标按"被点的那一行之后"算，而不是当前选中项——待审筛选下这一行
        # 已被删掉、选中项被清空，用选中项会跳到第二条
        if _ok and action == 'mark_reject':
            # 保留原有节奏：人工判误报后自动跳下一条可见片段。
            # 视频级自动切换（得分+人物两个条件满足）独立在其他保存动作里判断，
            # 不再抢占这里的“打叉→下一条”。
            _nxt = _next_visible_after(idx)
            if _nxt is not None:
                asyncio.create_task(_on_preview_clip(_nxt))

    async def _on_set_points(idx, pts):
        """人工给该球打 1/2/3 分（0 = 清除）。设分即记为 √，统计按 √ 片段求和。"""
        if _cards_video["path"] is None:
            if not _is_live_review() and _refuse_if_busy():
                return
        vp = _cards_video["path"]
        _clips = _cards_clips()
        if not isinstance(idx, int) or not (0 <= idx < len(_clips)):
            return
        view_key = _active_view_key()
        history_path = vp or state.video_state.get('path')
        try:
            pts = int(pts or 0)
        except (TypeError, ValueError):
            pts = 0
        _clips[idx]["points"] = pts or None
        if pts:
            _clips[idx]["mark"] = "keep"
            _clips[idx]["mark_source"] = "manual"
            _apply_mark_local(idx, 'keep', sync_inspector=False)
        _update_points_local(idx, pts)
        _review_saving()
        from nicegui import run
        _, status = await run.io_bound(
            detection.clip_action, "set_points", idx, video_path=vp, points=pts,
            clips_override=_clips, history_path=history_path)
        _save_ok = not _save_failed(status)
        if not _save_ok:
            _save_ok = await _sync_labels_with_retry(history_path, _clips, view_key)
            if _save_ok:
                _ts = _clips[idx].get('ts') or 0
                status = (f"第 {idx+1} 个片段（{_ts:.1f}s）→ "
                          f"{str(pts) + ' 分' if pts else '已清除得分'}（已自动补写）")
        if _active_view_key() != view_key:
            return
        _set_status(status, 'info')
        _review_saved(status)
        if not _save_ok:
            ui.notify('得分未能写入历史，请勿刷新页面；再点一次该球会自动补写', type='negative')
        # 打分即视为进球 → 紧接着弹人物归属，省掉「再点一次选择人物」。
        # 只在确实记了分时弹（清除得分不弹），刚点完的 idx 直接复用。
        # 若得分+人物都已全部确认则自动切下一视频，不再弹人物框。
        if pts:
            _switched = False
            if _save_ok:
                _switched = await _maybe_auto_advance_video(vp)
            if not _switched:
                _on_person_clip(idx)

    async def _on_highlights():
        vp = _cards_video["path"]
        # ===== 流水线分支：批量检测运行中，对快照视频生成集锦 =====
        # hl_busy 小锁与取消事件都归 detection.generate_highlights 管理
        # （不占全局任务锁，state 模块级跨页面连接共享，NVENC 与 CUDA 可并行）
        if vp is not None and state.current_task() == 'batch':
            if state.hl_busy["on"]:
                # 生成中再次点击 → 请求取消（与检测/批量按钮的交互一致）
                state.hl_cancel_event.set()
                hl_mini_text.set_text('正在取消集锦...')
                return
            from nicegui import run
            state.hl_cancel_event.clear()
            # 显示集锦迷你进度条（不占右侧进度面板，那边正显示批量进度）
            hl_progress_strip.classes(remove='hidden')
            hl_mini_bar.set_value(0)
            hl_mini_text.set_text(f'集锦: {os.path.basename(vp)}')
            state.set_live('hl', 0, f'集锦: {os.path.basename(vp)}', mini=True)

            def _hl_progress(pct, msg):
                try:
                    state.set_live('hl', pct, msg, mini=True)  # 先写槽
                    hl_mini_bar.set_value(pct / 100)
                    hl_mini_text.set_text(f'集锦 {pct:.0f}%')
                except Exception:
                    pass

            _set_status(f'正在为 {os.path.basename(vp)} 生成集锦（后台检测不受影响）...', 'busy')
            try:
                path, status = await run.io_bound(
                    detection.generate_highlights, hl_pre_roll.value, hl_post_roll.value,
                    hl_min_gap.value, _hl_progress, vp,
                    person_filter=(hl_person_select.value or None))
            except Exception as _e:
                import traceback
                path, status = None, f"❌ 集锦生成异常: {_e}\n{traceback.format_exc()}"
            finally:
                # hl_busy 由 generate_highlights 内部 finally 释放（锁归任务本体：
                # 刷新页面只是本页不再自动刷新，后台线程仍在跑——事件协程被调度为
                # 全局任务，client 删除不会取消它；UI 提前重置会让新页面对同一视频
                # 再次启动集锦，两线程写同一输出文件）；UI 只收迷你条
                hl_progress_strip.classes(add='hidden')
                state.clear_live('hl')
            if path and os.path.exists(path):
                ui.download(path)
            _set_status(status, 'ok' if path and os.path.exists(path) else 'err')
            return
        token = _try_acquire('highlights')
        if not token:
            return
        # 非流水线集锦使用 cancel_event 作为剪辑取消检查；cancel_event 只在
        # detect/batch 启动处 clear。若用户之前取消过检测/批量，flag 残留会让
        # 本次集锦"第一段即判取消"（幽灵取消）。已独占任务锁、无并发任务，
        # 且非流水线导出本就没有取消 UI，此处 clear 不损失任何功能。
        state.cancel_event.clear()
        from nicegui import run
        # 在右侧预览区显示进度
        _show_right_pane('progress')
        progress_bar.set_value(0)
        progress_text.set_text('正在生成集锦...')
        progress_detail.set_text('')
        state.set_live('hl', 0, '正在生成集锦...')

        def _progress_callback(pct, msg):
            try:
                state.set_live('hl', pct, msg)  # 先写槽
                progress_bar.set_value(pct / 100)
                # 主行短状态 + 详情行完整消息，避免两行重复
                progress_text.set_text('正在生成集锦...')
                progress_detail.set_text(msg)
            except Exception:
                pass

        _set_status('正在生成集锦...', 'busy')
        try:
            path, status = await run.io_bound(
                detection.generate_highlights, hl_pre_roll.value, hl_post_roll.value,
                hl_min_gap.value, _progress_callback, vp, task_token=token,
                person_filter=(hl_person_select.value or None))
        except Exception as _e:
            import traceback
            path, status = None, f"❌ 集锦生成异常: {_e}\n{traceback.format_exc()}"
            state.release_task(token)  # io_bound 未启动/启动即异常时后台 finally 不会执行
        # 正常路径锁由 generate_highlights 内部 finally 释放（锁归任务本体）
        state.clear_live('hl')

        if path and os.path.exists(path):
            ui.download(path)
            highlights_video_el.set_source(path)
            _tab_hl.classes(remove='hidden')  # 有集锦后才出现「集锦」页签
            _show_right_pane('highlights')
        else:
            _show_right_pane('preview')
        _set_status(status, 'ok' if path and os.path.exists(path) else 'err')

    async def _on_fullgame_highlights():
        """整场集锦：合并同场全部视频（四节），按当前人物筛选导出。

        批量模式 = 扫描过的文件夹；单视频模式 = 自动发现当前视频所在文件夹
        的同场视频（detection.generate_highlights_fullgame 内回退）。
        """
        if not state.batch_files and not state.video_state.get("path"):
            _set_status('❌ 整场导出需要视频：请先加载视频或扫描文件夹', 'err')
            return
        # 流水线分支：批量检测运行中（与单视频流水线集锦共用 hl_busy 小锁）
        if state.current_task() == 'batch':
            if state.hl_busy["on"]:
                state.hl_cancel_event.set()
                hl_mini_text.set_text('正在取消集锦...')
                return
            from nicegui import run
            state.hl_cancel_event.clear()
            hl_progress_strip.classes(remove='hidden')
            hl_mini_bar.set_value(0)
            hl_mini_text.set_text('整场集锦生成中')
            state.set_live('hl', 0, '整场集锦生成中', mini=True)

            def _hl_progress(pct, msg):
                try:
                    state.set_live('hl', pct, msg, mini=True)  # 先写槽
                    hl_mini_bar.set_value(pct / 100)
                    hl_mini_text.set_text(f'整场集锦 {pct:.0f}%')
                except Exception:
                    pass

            _set_status('正在生成整场集锦（后台检测不受影响）...', 'busy')
            try:
                path, status = await run.io_bound(
                    detection.generate_highlights_fullgame,
                    (hl_person_select.value or None),
                    hl_pre_roll.value, hl_post_roll.value, hl_min_gap.value,
                    _hl_progress)
            except Exception as _e:
                import traceback
                path, status = None, f"❌ 整场集锦生成异常: {_e}\n{traceback.format_exc()}"
            finally:
                hl_progress_strip.classes(add='hidden')
                state.clear_live('hl')
            if path and os.path.exists(path):
                ui.download(path)
            _set_status(status, 'ok' if path and os.path.exists(path) else 'err')
            return
        token = _try_acquire('highlights')
        if not token:
            return
        # 同 _on_highlights：非流水线整场集锦以 cancel_event 为取消检查，
        # 残留的取消 flag 会造成幽灵取消（第一段即失败）；独占锁后 clear
        state.cancel_event.clear()
        from nicegui import run
        _show_right_pane('progress')
        progress_bar.set_value(0)
        progress_text.set_text('正在生成整场集锦...')
        progress_detail.set_text('')
        state.set_live('hl', 0, '正在生成整场集锦...')

        def _progress_callback(pct, msg):
            try:
                state.set_live('hl', pct, msg)  # 先写槽
                progress_bar.set_value(pct / 100)
                progress_text.set_text('正在生成整场集锦...')
                progress_detail.set_text(msg)
            except Exception:
                pass

        _set_status('正在生成整场集锦...', 'busy')
        try:
            path, status = await run.io_bound(
                detection.generate_highlights_fullgame,
                (hl_person_select.value or None),
                hl_pre_roll.value, hl_post_roll.value, hl_min_gap.value,
                _progress_callback, token)
        except Exception as _e:
            import traceback
            path, status = None, f"❌ 整场集锦生成异常: {_e}\n{traceback.format_exc()}"
            state.release_task(token)  # io_bound 未启动/启动即异常时后台 finally 不会执行
        state.clear_live('hl')

        if path and os.path.exists(path):
            ui.download(path)
            highlights_video_el.set_source(path)
            _tab_hl.classes(remove='hidden')  # 有集锦后才出现「集锦」页签
            _show_right_pane('highlights')
        else:
            _show_right_pane('preview')
        _set_status(status, 'ok' if path and os.path.exists(path) else 'err')

    # 历史记录选中项（按视频路径记录，而非列表索引：
    # 新检测会插入/覆盖记录使索引整体移动，旧索引会指向错误的行）
    _selected_history = {"video": None}

    async def _refresh_history():
        history_list.clear()
        try:
            from nicegui import run
            records = await run.io_bound(state.load_history)
        except OSError as e:
            with history_list:
                ui.label(f'历史记录暂时无法读取（{e}）').classes('text-xs p-3').style(
                    'color: var(--err)')
            return
        if not records:
            with history_list:
                ui.label('暂无历史记录').classes('text-[11.5px] p-3').style(
                    'color: var(--text-secondary)')
            return
        for i, r in enumerate(records):
            video = r.get("video", "")
            labels = r.get("labels") or {}
            n_goals = len(r.get("goals", []))
            n_kept = len(labels.get("kept") or [])
            n_deleted = len(labels.get("deleted") or [])
            n_pending = max(0, n_goals - n_kept - n_deleted)
            n_manual = n_kept + n_deleted
            _date, _section = _parse_video_label(video)
            _label = f'{_date} · {_section}' if _section else _date
            _when = (r.get("time") or "")[5:16] or '—'
            selected = (_selected_history["video"] is not None
                        and video == _selected_history["video"])
            row_cls = 'history-row selected' if selected else 'history-row'
            with history_list:
                def _make_click(rec_video):
                    async def _on_click():
                        _selected_history["video"] = rec_video
                        history_dialog.close()  # 先关弹窗，加载进度在底栏可见
                        await _on_load_history(rec_video)
                    return _on_click

                # 表格行：日期·节次 / 进球 / 待确认 / 标签 / 最后修改 / 打开
                with ui.row().classes(
                        f'w-full items-center gap-2 cursor-pointer {row_cls}').style(
                        'padding: 9px 12px; border-bottom: 1px solid rgba(255,255,255,0.045);'
                ).on('click', _make_click(video)):
                    ui.label(_label).classes('text-[12.5px] font-bold truncate').style(
                        'flex: 0 0 34%; color: var(--text-primary);')
                    ui.label(str(n_goals)).classes('text-[12.5px] font-mono').style(
                        'flex: 0 0 9%; color: var(--text-primary);')
                    ui.label(str(n_pending)).classes('text-[12.5px] font-mono').style(
                        f'flex: 0 0 9%; '
                        f'color: {"var(--warn-soft)" if n_pending else "var(--text-secondary)"};')
                    with ui.row().classes('items-center gap-1').style('flex: 1; min-width: 0;'):
                        ui.label(f'含人工 {n_manual}').classes(
                            'text-[10.5px] rounded-full px-1.5').style(
                            'color: var(--info-soft); border: 1px solid var(--info-border); '
                            'background: var(--info-weak);')
                        if n_pending:
                            ui.label(f'{n_pending} 待审').classes(
                                'text-[10.5px] rounded-full px-1.5').style(
                                'color: var(--warn-soft); border: 1px solid var(--warn-border); '
                                'background: var(--warn-weak);')
                    ui.label(_when).classes('text-[11.5px] font-mono').style(
                        'flex: 0 0 17%; color: var(--text-secondary);')
                    ui.button('打开').props('flat dense no-caps').classes('text-[11px]').style(
                        'flex: 0 0 60px; color: var(--accent); '
                        'border: 1px solid rgba(34, 211, 238, 0.45);')

    async def _open_history():
        await _refresh_history()
        history_dialog.open()

    async def _ask_ai_backfill(video_path, n_missing, n_total):
        """历史记录片段缺 AI 分数时，先问用户要不要现在补跑四臂复核。

        补跑是分钟级开销（A 臂逐帧 YOLO 约 6.5 秒/候选），静默跑会让界面看着
        像卡死；不补跑也能正常看结果，只是片段全部要人工判定。
        对话框被外因关闭（页面断开等）时返回 False：宁可少跑，不可乱跑。
        """
        from nicegui import ui
        _eta_min = max(1, int(round(n_missing * 6.5 / 60)))
        with ui.dialog() as dlg, ui.card().classes('p-4 gap-3'):
            ui.label('是否补跑 AI 识别').classes('text-lg font-bold')
            ui.label(f'{os.path.basename(video_path)}\n'
                     f'该记录 {n_total} 个片段里有 {n_missing} 个还没有 AI 分数。\n'
                     f'补跑四臂复核约需 {_eta_min} 分钟；不补跑则片段全部需人工判定，\n'
                     f'之后重开这条记录仍可补跑。').classes('text-sm whitespace-pre-line')
            with ui.row().classes('w-full justify-end gap-2'):
                ui.button('直接加载', on_click=lambda: dlg.submit(False)).props('ripple').style(
                    'background: var(--bg-elevated); color: var(--text-secondary)')
                ui.button('补跑 AI', on_click=lambda: dlg.submit(True)).props('ripple').style(
                    'background: var(--accent); color: var(--bg-canvas)')
        # persistent：禁止点遮罩/ESC 关闭，避免误触变成「静默不跑」
        dlg.props('persistent')
        # N12：对话框 await 结束后只会被 close（hide），元素本身留在页面树里
        # （NiceGUI 文档明说 dialog 是元素，"either create it only once ... or
        # remove it"）→ 每次加载缺分数的历史记录都会残留一个。放 finally 回收；
        # client 已被删时该对话框已由 canary 删除，故先判 is_deleted。
        try:
            return bool(await dlg)
        finally:
            if not dlg.is_deleted:
                dlg.delete()

    async def _on_load_history(rec_video=None):
        """按视频路径加载历史记录（非索引：新检测插入会使索引整体位移，点旧行会加载错记录）。"""
        # 先问「要不要补跑 AI 复核」——必须放在拿任务锁之前：用户思考弹窗可能几秒
        # 到几十秒，占着进程级任务锁期间其他页面的检测/加载/集锦全都会被拒。
        # （注意别把这里理解成"断连会取消协程所以靠取消兜底"：NiceGUI 3.16 把事件
        # 协程经 background_tasks 调度为全局任务，client 删除不会取消它，协程照常
        # 走完，只是元素操作退化为静默 no-op；不占锁是唯一正确的理由。）
        ai_backfill = True
        if rec_video and goal_verifier.is_enabled():
            try:
                _need, _n_miss, _n_tot = detection.history_missing_scores(rec_video)
            except Exception:
                _need = False
            if _need:
                ai_backfill = await _ask_ai_backfill(rec_video, _n_miss, _n_tot)
        token = _try_acquire('load')
        if not token:
            return
        try:
            records = state.load_history()
        except OSError as e:
            state.release_task(token)  # 后台未启动，UI 侧释放
            _set_status(f'历史记录暂时无法读取（{e}），请稍后重试', 'err')
            return
        rec = next((r for r in records if r.get("video") == rec_video), None)
        if rec is None:
            state.release_task(token)  # 后台未启动，UI 侧释放
            _set_status('历史记录不存在（可能已被覆盖），请刷新列表', 'err')
            await _refresh_history()
            return

        # 显示进度
        _show_right_pane('progress')
        progress_bar.set_value(0)
        progress_text.set_text('正在加载历史记录...')
        progress_detail.set_text('')

        def _progress_callback(pct, msg):
            try:
                progress_bar.set_value(pct / 100)
                # 主行短状态 + 详情行完整消息，避免两行重复
                progress_text.set_text('正在加载历史记录...')
                progress_detail.set_text(msg)
            except Exception:
                pass

        from nicegui import run
        try:
            result = await run.io_bound(detection.on_load_history,
                                         records.index(rec), _progress_callback,
                                         ai_backfill=ai_backfill,
                                         task_token=token)
            frame, info, status = result
        except Exception as _e:
            import traceback
            frame, info, status = None, "", f"❌ 加载历史异常: {_e}\n{traceback.format_exc()}"
            state.release_task(token)  # io_bound 未启动/启动即异常时后台 finally 不会执行
        # 正常路径锁由 on_load_history 内部 finally 释放（锁归任务本体）

        _show_right_pane('preview')
        if frame is not None:
            preview_image.set_source(video_utils.frame_to_base64(frame))
            _sync_frame_selector()
        # 同步路径输入框，显示当前加载的视频
        if state.video_state["path"]:
            path_input.set_value(state.video_state["path"])
            _selected_history["video"] = state.video_state["path"]
        # 加载历史 = 单视频模式：隐藏批量面板（state 层已清 batch 三件套），
        # 并复位快照查看指针——否则此前批量快照查看残留的 _cards_video["path"]
        # 会让列表/√×/导出仍作用在旧快照视频上，历史记录看似加载实则操作错对象
        batch_panel.classes(add='hidden')
        batch_switch.visible = False  # 历史加载回到单视频模式，左栏切换器一并隐藏
        _cards_video["path"] = None
        _list_sel["idx"] = None
        _reset_list_filter()
        _reset_highlights_view()
        info_text.set_text(info)
        _set_status(status or info or '历史记录加载失败，请检查源视频是否存在',
                    'ok' if frame is not None else 'err')
        _refresh_result_cards()

    # ===== 运行中任务 UI 恢复（跨刷新） =====
    # NiceGUI 刷新会重建页面并重置所有 UI；任务线程持模块级锁继续跑，进度回调
    # 写的旧元素已不在页面里（对已删 client 的元素操作会静默失效，协程不会被取消）。
    # 此处每 0.4s 轮询共享进度槽：任务运行中恢复按钮=取消、进度条/迷你条与阶段消息；
    # 任务结束（槽清空）自动复位按钮与进度条。
    # 两点克制（都在下面有注释）：①已受理的取消不被复位（_CANCEL_REQ）；
    # ②只在用户没在看片段/集锦时自动切进度面板（_auto_show_progress）。
    def _sync_live_ui():
        try:
            d = state.live_progress["detect"]
            if d is not None:
                if _CANCEL_REQ["detect"]:
                    # 已请求取消但任务还没结束：维持"正在取消..."+禁用。
                    # 若在这里复位回"取消"+enable，点过取消后按钮会每 0.4s 变回可点，
                    # 防重复点击的形状就没了（且用户看不到取消已被受理）
                    if detect_btn.text != '正在取消...':
                        detect_btn.set_text('正在取消...')
                        detect_btn.disable()
                elif detect_btn.text != '取消':
                    detect_btn.set_text('取消')
                    detect_btn.enable()
                _auto_show_progress()
                progress_bar.set_value(d["pct"] / 100)
                progress_text.set_text('检测中...' if d["pct"] < 80 else '生成预览片段...')
                progress_detail.set_text(d["msg"])
                # 首个实时片段落盘提示：进度页显示可点击入口 + 全页 toast 一次
                if not _live_first["active"]:
                    _live_first["active"] = True
                    _live_first["notified"] = False
                _n_live = len(state.last_goal_clips)
                _hint = (f'已实时生成 {_n_live} 个片段 · 点击审核 →'
                         if _n_live > 0 else '')
                if _live_first["hint"] != _hint:
                    _live_first["hint"] = _hint
                    if _hint:
                        live_hint_btn.set_text(_hint)
                        live_hint_btn.classes(remove='hidden')
                    else:
                        live_hint_btn.classes(add='hidden')
                if _n_live > 0 and not _live_first["notified"]:
                    _live_first["notified"] = True
                    ui.notify('首个片段已生成，可开始边跑边审', type='positive',
                              position='top', timeout=2400)
                # P1 实时出片：检测跑着的过程中，用户切到「结果片段」页时，
                # 每新增一个进球就增量刷新一次列表（进度页不受影响）
                if _right_pane["mode"] == 'result' and _cards_video["path"] is None:
                    _n_now = len(state.last_goal_clips)
                    if _n_now != _live_clip_n["n"]:
                        _live_clip_n["n"] = _n_now
                        _refresh_result_cards()
                        # 首个实时片段出现且播放器还没加载本场任何片段时直接起播；
                        # 正在看旧片段（_result_src 命中当前列表）则不打断。
                        _live_sel = _list_sel.get("idx")
                        _live_paths = {c.get("path") for c in state.last_goal_clips}
                        if (_live_sel is not None
                                and _result_src["path"] not in _live_paths):
                            ui.timer(0, lambda _i=_live_sel: _on_preview_clip(_i),
                                     once=True)
                # 进度同步到底栏（P1-6：进度→状态栏；右侧面板保留详细阶段）
                result_status.set_text(f'{d["pct"]:.0f}% · {d["msg"]}')
            else:
                # 任务已真正结束（进度槽清空）：取消标记随之失效，按钮复位
                _CANCEL_REQ["detect"] = False
                if detect_btn.text in ('取消', '正在取消...'):
                    detect_btn.set_text('开始识别')
                    detect_btn.enable()
                if _live_first["active"]:
                    _live_first["active"] = False
                    _live_first["hint"] = ""
                    live_hint_btn.classes(add='hidden')
            b = state.live_progress["batch"]
            # 非检测期停留在「结果片段」页：片段数变化（后台复核/历史变化）时也补一次
            if (d is None and b is None and _right_pane["mode"] == 'result'
                    and _cards_video["path"] is None):
                _n_idle = len(state.last_goal_clips)
                if _n_idle != _live_clip_n["n"]:
                    _live_clip_n["n"] = _n_idle
                    _refresh_result_cards()
            if b is not None:
                if _CANCEL_REQ["batch"]:
                    if batch_run_btn.text != '正在取消...':
                        batch_run_btn.set_text('正在取消...')
                        batch_run_btn.disable()
                elif batch_run_btn.text != '取消':
                    batch_run_btn.set_text('取消')
                    batch_run_btn.enable()
                batch_progress_strip.classes(remove='hidden')
                batch_mini_bar.set_value(b["pct"] / 100)
                batch_mini_text.set_text(f"{b['pct']:.0f}%")
                # 主进度面板也要恢复：批量的进度回调写的是**刷新前**那批元素
                # （已不在页面里，赋值静默失效），此处不补的话刷新后面板停在控件
                # 默认态——恰好是「检测中...」+ 空详情 + 进度条 0，看着像卡死。
                # 与 detect/hl 两个分支保持同样口径（右侧面板被预览顶掉时用户可点
                # 左侧迷你条切回进度视图，那里必须是活的）
                progress_bar.set_value(b["pct"] / 100)
                progress_text.set_text(b["msg"])
                progress_detail.set_text(b["msg"])
                result_status.set_text(f'{b["pct"]:.0f}% · {b["msg"]}')
                # ===== 批量边跑边审：当前识别视频的实时片段同步到结果页 =====
                # 只有后台已经把全局显示别名绑到"当前识别视频"的场次时才同步，
                # 避免批量换场间隙把上一场片段显示到下一场标题下。
                _act_v = state.batch_current_video
                _act_sess = (state.session_for(_act_v, create=False)
                             if _act_v else None)
                _act_on = bool(_act_sess) and (state.last_goal_clips is _act_sess["clips"])
                if _act_on:
                    _n_live = len(state.last_goal_clips)
                    if _cards_video["path"] is None:
                        if _live_batch["video"] != _act_v:
                            # 切到下一场：列表/筛选/播放器同步换场
                            _live_batch.update(video=_act_v, n=_n_live,
                                               notified=False, hint="")
                            _list_sel["idx"] = None
                            _reset_list_filter()
                            _refresh_result_cards()
                            _sync_after_view_switch()
                        elif _n_live != _live_batch["n"]:
                            _live_batch["n"] = _n_live
                            if _right_pane["mode"] == 'result':
                                _refresh_result_cards()
                                _live_paths = {c.get("path") for c in state.last_goal_clips}
                                if _result_src["path"] not in _live_paths:
                                    _result_src["path"] = None
                                    try:
                                        result_video_el.run_method('pause')
                                    except Exception:
                                        pass
                                    try:
                                        result_video_el.set_source('')
                                    except Exception:
                                        pass
                                    _live_sel = _list_sel.get("idx")
                                    if _live_sel is not None:
                                        ui.timer(0, lambda _i=_live_sel: _on_preview_clip(_i),
                                                 once=True)
                    # 进度面板里的可点击入口（即使正在看已完成快照也显示实时数量）
                    _hint = (f'已实时生成 {_n_live} 个片段 · 点击审核 →'
                             if _n_live > 0 else '')
                    if _live_batch["hint"] != _hint:
                        _live_batch["hint"] = _hint
                        if _hint:
                            live_hint_btn.set_text(_hint)
                            live_hint_btn.classes(remove='hidden')
                        else:
                            live_hint_btn.classes(add='hidden')
                    if _n_live > 0 and not _live_batch["notified"]:
                        _live_batch["notified"] = True
                        ui.notify('首个片段已生成，可开始边跑边审', type='positive',
                                  position='top', timeout=2400)
                elif _live_batch["hint"]:
                    _live_batch["hint"] = ""
                    live_hint_btn.classes(add='hidden')
            else:
                _CANCEL_REQ["batch"] = False
                if batch_run_btn.text != '批量识别':
                    batch_run_btn.set_text('批量识别')
                    batch_run_btn.enable()
                batch_progress_strip.classes(add='hidden')
                if _live_batch["active"] or _live_batch["hint"]:
                    _live_batch.update(active=False, video=None, n=-1,
                                       notified=False, hint="")
                    live_hint_btn.classes(add='hidden')
            h = state.live_progress["hl"]
            if h is not None:
                if h.get("mini"):
                    hl_progress_strip.classes(remove='hidden')
                    hl_mini_bar.set_value(h["pct"] / 100)
                    hl_mini_text.set_text(h["msg"])
                else:
                    _auto_show_progress()
                    progress_bar.set_value(h["pct"] / 100)
                    progress_text.set_text('正在生成集锦...')
                    progress_detail.set_text(h["msg"])
            else:
                hl_progress_strip.classes(add='hidden')
            # ===== AI 复核（独立任务，P1-5）=====
            v = state.live_progress["verify"]
            if v is not None:
                if not _verify_ui["running"]:
                    _verify_ui["running"] = True
                    verify_stop_btn.classes(remove='hidden')
                    verify_stop_btn.set_text('取消复核')
                    verify_stop_btn.enable()
                if v.get("pct", 0) > 0:
                    # 真正开始推理才占用主进度面板（排队时只在状态栏提示，
                    # 避免把检测/批量的进度条顶掉）
                    _auto_show_progress()
                    progress_bar.set_value(v["pct"] / 100)
                    progress_text.set_text('AI 复核中...')
                    progress_detail.set_text(v["msg"])
                elif state.live_progress["detect"] is None and state.live_progress["batch"] is None:
                    result_status.set_text(v["msg"])
            elif _verify_ui["running"]:
                _verify_ui["running"] = False
                verify_stop_btn.classes(add='hidden')
                verify_stop_btn.set_text('取消复核')
                verify_stop_btn.enable()
                # 复核结束/取消后把状态与视图收回来：否则会一直停在
                # 「AI 复核排队中...」+ 进度面板，看起来像还在跑
                try:
                    _sess = state.session_for(state.video_state.get('path') or '')
                    _vm = (_sess or {}).get('verify_msg') or 'AI 复核已结束'
                except Exception:
                    _vm = 'AI 复核已结束'
                result_status.set_text(_vm)
                # 仅在仍停留在进度面板时切回结果页；用户已手动切到原始预览或其它视图则不打断
                if state.live_progress.get('detect') is None \
                        and state.live_progress.get('batch') is None \
                        and _right_pane["mode"] == 'progress':
                    _show_right_pane('result')
            # L5：AI 开关的实际状态是进程级全局量，ui.switch 只在建页时读一次 →
            # 其他标签页切换后本页开关显示会与实际不符。timer 顺手同步（仅在
            # 真的不一致时才写，否则每 0.4s 下发一次无意义的更新；写入期间用
            # _syncing_ai_switch 挡住 on_change 回环）。同步后卡片上的 AI 徽标/
            # 分诊计数也要跟着变，否则开关与实际呈现仍不一致。
            _ai_now = bool(goal_verifier.is_enabled())
            if bool(ai_verify_switch.value) != _ai_now:
                _syncing_ai_switch["on"] = True
                try:
                    ai_verify_switch.set_value(_ai_now)
                finally:
                    _syncing_ai_switch["on"] = False
                _refresh_result_cards_soon()  # 整列表重建让出本轮 timer
        except Exception:
            pass

    async def _fill_thumb_tick():
        """每 tick 补 2 张片段缩略图：解码放 io_bound，命中磁盘缓存则近乎无耗时。"""
        if not _thumb_pending:
            return
        batch = _thumb_pending[:2]
        del _thumb_pending[:2]
        from nicegui import run

        async def _one(el, path):
            try:
                uri = await run.io_bound(_thumb_for, path)
            except Exception:
                uri = None
            if uri:
                try:
                    el.set_source(uri)
                except Exception:
                    pass  # 行已被下一次重建移除

        await asyncio.gather(*(_one(el, path) for el, path in batch))

    ui.timer(0.3, _fill_thumb_tick)
    ui.timer(0.4, _sync_live_ui)

    # 页面初始化：不自动加载历史列表（空白初始状态），点「刷新」才加载
    _refresh_result_cards()
    # 跨刷新恢复「批量文件夹模式」：batch_panel 是每页新建的 UI（建页时是 hidden），
    # 而 state.batch_files 是进程级状态、刷新后依然在 → 旧实现只靠 _on_load 显示
    # 面板，刷新一次面板就没了；更糟的是任务运行中 _on_load 被 _refuse_if_busy
    # 拦住，用户连"重新加载文件夹"都点不了，只能干等本批跑完。故建页时按 state
    # 直接恢复面板与列表（与 _sync_live_ui「运行中任务 UI 恢复」同一意图）。
    if state.batch_files:
        batch_panel.classes(remove='hidden')
        _refresh_batch_list()


# ============ 启动 ============

if __name__ == "__main__":
    # 日志落盘（控制台 + cache/logs/app.log 按日轮转）：
    # 不再依赖 start 脚本 tee，直接 python demo_nicegui.py 启动也有日志文件
    # （输出目录由 cutter/state 各自按需 makedirs，无需在此预创建）
    state.setup_logging()

    # YOLO/CUDA 自检已在模块加载时完成（见 _yolo_selfcheck），
    # 失败/降级时页面顶部横幅提示。

    # 端口可用 BBALL_PORT 环境变量覆盖（start.sh / start.bat 同源读取）
    ui.run(host="127.0.0.1", port=int(os.environ.get("BBALL_PORT", "7871")),
           favicon=str(ROOT / 'assets' / 'logo' / 'favicon.ico'),
           title="进球集锦助手", dark=True, reload=False)
