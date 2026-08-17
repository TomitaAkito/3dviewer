import sys
import os
import json
import datetime
import numpy as np
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QHBoxLayout, 
                             QVBoxLayout, QPushButton, QComboBox, 
                             QLabel, QSlider, QGroupBox, QCheckBox, QColorDialog, 
                             QFileDialog, QProgressDialog, QMessageBox, QScrollArea)
from PySide6.QtCore import Qt, QThread, Signal, QEvent, QTimer
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QShortcut, QKeySequence, QColor, QCursor, QIcon
import pyvista as pv
from pyvistaqt import QtInteractor
import vtk
import imageio
import shutil

# VTKの警告ログをオフにする
vtk.vtkObject.GlobalWarningDisplayOff()

# ==========================================
# バックグラウンドで読み込みを行うスレッドクラス
# ==========================================
class ModelLoaderThread(QThread):
    finished_signal = Signal(object, bool, str, str)
    error_signal = Signal(str)
    progress_signal = Signal(str)

    def __init__(self, file_path, safe_mtl_func):
        super().__init__()
        self.file_path = file_path
        self.safe_mtl_func = safe_mtl_func

    def create_safe_obj(self, obj_path):
        safe_obj_path = obj_path + ".safe.obj"
        file_size = os.path.getsize(obj_path)
        processed_size = 0
        last_percent = -1

        with open(obj_path, 'r', encoding='utf-8', errors='ignore') as f_in, \
             open(safe_obj_path, 'w', encoding='utf-8') as f_out:
            for line in f_in:
                processed_size += len(line.encode('utf-8'))
                percent = int((processed_size / file_size) * 100) if file_size > 0 else 0
                if percent != last_percent and percent % 5 == 0:
                    self.progress_signal.emit(f"OBJファイルの構造を最適化中... {percent}%\n(安全なファイルを生成しています)")
                    last_percent = percent

                if line.startswith('f '):
                    tokens = line.split()
                    new_tokens = ['f']
                    for t in tokens[1:]:
                        s1 = t.find('/')
                        if s1 != -1:
                            s2 = t.find('/', s1 + 1)
                            if s2 != -1:
                                if s1 + 1 == s2:
                                    t = t[:s1]
                                else:
                                    t = t[:s2]
                        new_tokens.append(t)
                    f_out.write(" ".join(new_tokens) + "\n")
                elif not line.startswith('vn '):
                    f_out.write(line)
        return safe_obj_path

    def run(self):
        try:
            mtl_path = self.file_path.replace('.obj', '.mtl').replace('.OBJ', '.MTL')
            has_mtl = os.path.exists(mtl_path)
            safe_mtl_path = ""
            target_obj_path = self.file_path
            
            self.progress_signal.emit("法線情報の有無を解析中...")
            has_normals_in_file = False
            with open(self.file_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    if line.startswith('vn '):
                        has_normals_in_file = True
                        break

            mesh = None
            if has_mtl:
                safe_mtl_path = self.safe_mtl_func(self.file_path, mtl_path)
                target_obj_path = self.create_safe_obj(self.file_path)
            else:
                self.progress_signal.emit("地形データを構築中...")
                mesh = pv.read(self.file_path)

            result_data = {
                'mesh': mesh,
                'has_normals': has_normals_in_file
            }
            self.finished_signal.emit(result_data, has_mtl, safe_mtl_path, target_obj_path)
            
        except Exception as e:
            self.error_signal.emit(str(e))

# ==========================================
# メインアプリケーションクラス
# ==========================================
class Research3DViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VCL - 3D Viewer")
        self.setGeometry(100, 100, 1280, 720)
        self.setAcceptDrops(True)
        self.current_file_path = None
        self.current_loaded_base = None 
        self.actor_states = {}
        self.has_normals = True 

        self.is_fly_mode = False
        self.mouse_locked = False
        self.yaw = 0.0
        self.pitch = 0.0
        self.keys = {
            Qt.Key_W: False, Qt.Key_A: False, Qt.Key_S: False, Qt.Key_D: False, 
            Qt.Key_Space: False, Qt.Key_Q: False, Qt.Key_Shift: False, Qt.Key_Control: False
        }
        self.fly_timer = QTimer(self)
        self.fly_timer.timeout.connect(self.fly_tick)

        if hasattr(sys, '_MEIPASS'):
            icon_path = os.path.join(sys._MEIPASS, 'icon.png')
        else:
            icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'icon.png')
        self.setWindowIcon(QIcon(icon_path))

        self.setStyleSheet("""
            QMainWindow { background-color: #F8F9FA; }
            QWidget { font-family: 'Segoe UI', -apple-system, sans-serif; font-size: 13px; color: #2C3E50; }
            QGroupBox { border: 1px solid #E0E0E0; border-radius: 6px; margin-top: 14px; background-color: #FFFFFF; padding-top: 15px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #34495E; font-weight: bold; }
            QPushButton { background-color: #FFFFFF; border: 1px solid #BDC3C7; border-radius: 4px; padding: 6px 12px; }
            QPushButton:hover { background-color: #F2F3F4; }
            QPushButton:pressed { background-color: #E5E7E9; }
            QComboBox { background-color: #FFFFFF; border: 1px solid #BDC3C7; border-radius: 4px; padding: 4px 8px; }
            QComboBox:hover { border: 1px solid #3498DB; }
            QSlider::groove:horizontal { border: 1px solid #BDC3C7; height: 4px; background: #ECF0F1; border-radius: 2px; }
            QSlider::handle:horizontal { background: #3498DB; border: none; width: 14px; margin: -5px 0; border-radius: 7px; }
            QSlider::handle:horizontal:hover { background: #2980B9; }
            QCheckBox { spacing: 8px; }
            QCheckBox::indicator { width: 16px; height: 16px; border-radius: 3px; border: 1px solid #BDC3C7; background-color: #FFFFFF; }
            QCheckBox::indicator:checked { background-color: #3498DB; border: 1px solid #3498DB; }
            QLabel { font-weight: 500; }
        """)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.bg_color = QColor("#FFFFFF")

        self.plotter = QtInteractor(self)
        self.plotter.set_background(self.bg_color.name()) 
        main_layout.addWidget(self.plotter.interactor, stretch=1)

        self.lbl_fly_overlay = QLabel("", self.plotter.interactor)
        self.lbl_fly_overlay.setStyleSheet("color: #FFFFFF; background-color: rgba(0, 0, 0, 180); padding: 20px; font-weight: bold; font-size: 14px; border-radius: 8px;")
        self.lbl_fly_overlay.hide()

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFixedWidth(360)
        scroll_area.setFrameShape(QScrollArea.NoFrame)
        scroll_area.setStyleSheet("QScrollArea { background-color: #F8F9FA; border-left: 1px solid #E0E0E0; }")
        
        control_panel = QWidget()
        control_panel.setStyleSheet("background-color: #F8F9FA;")
        control_layout = QVBoxLayout(control_panel)
        control_layout.setContentsMargins(15, 15, 15, 15)
        control_layout.setSpacing(12)
        scroll_area.setWidget(control_panel)
        main_layout.addWidget(scroll_area)

        self.plotter.remove_all_lights()
        self.lights = {
            "light1": pv.Light(light_type='scene light', intensity=0.8),
            "light2": pv.Light(position=(-1, 0.5, 0), light_type='camera light', intensity=0.4),
            "light3": pv.Light(position=(0, -1, 0), light_type='camera light', intensity=0.2)
        }
        self.plotter.add_light(self.lights["light1"])
        self.plotter.add_light(self.lights["light2"])
        self.plotter.add_light(self.lights["light3"])
        
        self.ambient_color = QColor("#FFFFFF") 
        self.ambient_intensity = 30

        top_btn_layout = QHBoxLayout()
        self.btn_save = QPushButton("設定の保存")
        self.btn_save.setStyleSheet("background-color: #3498DB; color: white; font-weight: bold; border: none;")
        self.btn_save.setCursor(QCursor(Qt.PointingHandCursor))
        self.btn_save.clicked.connect(self.save_settings)
        top_btn_layout.addWidget(self.btn_save)

        self.btn_load = QPushButton("設定の読込")
        self.btn_load.setStyleSheet("background-color: #FFFFFF; color: #3498DB; font-weight: bold; border: 1px solid #3498DB;")
        self.btn_load.setCursor(QCursor(Qt.PointingHandCursor))
        self.btn_load.clicked.connect(self.load_settings)
        top_btn_layout.addWidget(self.btn_load)
        control_layout.addLayout(top_btn_layout)

        lighting_group = QGroupBox("環境と照明")
        lighting_layout = QVBoxLayout(lighting_group)
        
        self.btn_reset_lights = QPushButton("💡 光源・環境光を初期状態にリセット")
        self.btn_reset_lights.setStyleSheet("background-color: #E74C3C; color: white; font-weight: bold; padding: 6px; border-radius: 4px;")
        self.btn_reset_lights.setCursor(QCursor(Qt.PointingHandCursor))
        self.btn_reset_lights.clicked.connect(self.reset_lights_to_default)
        lighting_layout.addWidget(self.btn_reset_lights)

        self.btn_l1, self.sld_l1 = self.create_light_control(lighting_layout, "ライト 1 (メイン方向光)", "#FFFFFF", 80, self.update_light1)
        
        lighting_layout.addWidget(QLabel("┗ メインライトの向き (水平 / 垂直)"))
        l1_dir_row = QHBoxLayout()
        self.sld_l1_azi = QSlider(Qt.Horizontal)
        self.sld_l1_azi.setRange(0, 360)
        self.sld_l1_azi.setValue(45)
        self.sld_l1_azi.valueChanged.connect(self.update_light1_pos)
        
        self.sld_l1_ele = QSlider(Qt.Horizontal)
        self.sld_l1_ele.setRange(-90, 90)
        self.sld_l1_ele.setValue(45)
        self.sld_l1_ele.valueChanged.connect(self.update_light1_pos)
        
        l1_dir_row.addWidget(self.sld_l1_azi)
        l1_dir_row.addWidget(self.sld_l1_ele)
        lighting_layout.addLayout(l1_dir_row)

        self.btn_l2, self.sld_l2 = self.create_light_control(lighting_layout, "ライト 2 (補助光)", "#FFFFFF", 40, self.update_light2)
        self.btn_l3, self.sld_l3 = self.create_light_control(lighting_layout, "ライト 3 (下部光)", "#FFFFFF", 20, self.update_light3)

        lighting_layout.addWidget(QLabel("環境光 (Ambient)"))
        amb_row = QHBoxLayout()
        self.btn_amb = QPushButton()
        self.btn_amb.setFixedSize(24, 24)
        self.btn_amb.setCursor(QCursor(Qt.PointingHandCursor))
        self.btn_amb.setStyleSheet(f"background-color: {self.ambient_color.name()}; border: 1px solid #BDC3C7; border-radius: 12px;")
        self.btn_amb.clicked.connect(self.pick_ambient_color)
        
        self.sld_amb = QSlider(Qt.Horizontal)
        self.sld_amb.setRange(0, 100)
        self.sld_amb.setValue(self.ambient_intensity)
        self.sld_amb.valueChanged.connect(self.apply_ambient_settings)
        
        amb_row.addWidget(self.btn_amb)
        amb_row.addWidget(self.sld_amb)
        lighting_layout.addLayout(amb_row)
        control_layout.addWidget(lighting_group)

        material_group = QGroupBox("質感 (マテリアル)")
        material_layout = QVBoxLayout(material_group)
        
        self.chk_lighting = QCheckBox("ライティング（陰影）を有効化")
        self.chk_lighting.setChecked(True) 
        self.chk_lighting.stateChanged.connect(self.update_live_properties)
        material_layout.addWidget(self.chk_lighting)

        material_layout.addWidget(QLabel("基本の明るさ (Diffuse)"))
        self.sld_diffuse = QSlider(Qt.Horizontal)
        self.sld_diffuse.setRange(0, 100)
        self.sld_diffuse.setValue(85)
        self.sld_diffuse.valueChanged.connect(self.apply_material_settings)
        material_layout.addWidget(self.sld_diffuse)

        material_layout.addWidget(QLabel("反射の強さ (Specular)"))
        self.sld_specular = QSlider(Qt.Horizontal)
        self.sld_specular.setRange(0, 100)
        self.sld_specular.setValue(30)
        self.sld_specular.valueChanged.connect(self.apply_material_settings)
        material_layout.addWidget(self.sld_specular)

        material_layout.addWidget(QLabel("光沢の鋭さ (Specular Power)"))
        self.sld_spec_power = QSlider(Qt.Horizontal)
        self.sld_spec_power.setRange(1, 128) 
        self.sld_spec_power.setValue(30)
        self.sld_spec_power.valueChanged.connect(self.apply_material_settings)
        material_layout.addWidget(self.sld_spec_power)
        control_layout.addWidget(material_group)

        view_group = QGroupBox("表示モード")
        view_layout = QVBoxLayout(view_group)
        
        self.combo_style = QComboBox()
        self.combo_style.addItems(["デフォルト (Surface)", "ワイヤーフレーム", "ポイント"])
        self.combo_style.currentIndexChanged.connect(self.update_render_style)
        self.combo_style.setCursor(QCursor(Qt.PointingHandCursor))
        view_layout.addWidget(self.combo_style)

        self.chk_edges = QCheckBox("メッシュの線（エッジ）を表示")
        self.chk_edges.setChecked(False) 
        self.chk_edges.stateChanged.connect(self.update_live_properties)
        view_layout.addWidget(self.chk_edges)

        self.chk_grid = QCheckBox("環境グリッドを表示")
        self.chk_grid.stateChanged.connect(self.toggle_grid)
        view_layout.addWidget(self.chk_grid)

        self.chk_axes = QCheckBox("左下の軸 (XYZ) を表示")
        self.chk_axes.setChecked(True)
        self.chk_axes.stateChanged.connect(self.toggle_axes)
        view_layout.addWidget(self.chk_axes)

        view_layout.addWidget(QLabel("描画スタイル"))
        self.combo_render_mode = QComboBox()
        self.combo_render_mode.addItems(["単色表示 (グレー)", "マテリアル（テクスチャ）", "面の向き（法線: 表青/裏赤）"])
        self.combo_render_mode.setCurrentIndex(1)
        self.combo_render_mode.currentIndexChanged.connect(self.on_mode_changed)
        self.combo_render_mode.setCursor(QCursor(Qt.PointingHandCursor))
        view_layout.addWidget(self.combo_render_mode)

        self.chk_flip_normals = QCheckBox("法線を反転 (モデルが真っ黒な場合に)")
        self.chk_flip_normals.setChecked(False)
        self.chk_flip_normals.stateChanged.connect(self.update_live_properties)
        view_layout.addWidget(self.chk_flip_normals)

        bg_row = QHBoxLayout()
        bg_row.addWidget(QLabel("背景色"))
        self.btn_bg = QPushButton()
        self.btn_bg.setFixedSize(24, 24)
        self.btn_bg.setCursor(QCursor(Qt.PointingHandCursor))
        self.btn_bg.setStyleSheet(f"background-color: {self.bg_color.name()}; border: 1px solid #BDC3C7; border-radius: 12px;")
        self.btn_bg.clicked.connect(self.pick_bg_color)
        bg_row.addWidget(self.btn_bg)
        bg_row.addStretch()
        view_layout.addLayout(bg_row)
        control_layout.addWidget(view_group)

        camera_group = QGroupBox("カメラ制御")
        camera_layout = QVBoxLayout(camera_group)
        cam_btn_layout = QHBoxLayout()
        self.btn_focus = QPushButton("中心に合わせる (F)")
        self.btn_focus.setCursor(QCursor(Qt.PointingHandCursor))
        self.btn_focus.clicked.connect(self.focus_camera)
        cam_btn_layout.addWidget(self.btn_focus)
        
        self.btn_reset_cam = QPushButton("アングルリセット (R)")
        self.btn_reset_cam.setCursor(QCursor(Qt.PointingHandCursor))
        self.btn_reset_cam.clicked.connect(self.reset_camera_angle)
        cam_btn_layout.addWidget(self.btn_reset_cam)
        camera_layout.addLayout(cam_btn_layout)
        
        self.btn_export_vid = QPushButton("フルHD ターンテーブル出力 (MP4)")
        self.btn_export_vid.setStyleSheet("background-color: #2ECC71; color: white; font-weight: bold; padding: 10px; border: none; border-radius: 4px;")
        self.btn_export_vid.setCursor(QCursor(Qt.PointingHandCursor))
        self.btn_export_vid.clicked.connect(self.export_turntable_video)
        camera_layout.addWidget(self.btn_export_vid)
        
        self.btn_fly = QPushButton("🚁 フライトモード (自由飛行)")
        self.btn_fly.setStyleSheet("background-color: #9B59B6; color: white; font-weight: bold; padding: 10px; border: none; border-radius: 4px; margin-top: 5px;")
        self.btn_fly.setCursor(QCursor(Qt.PointingHandCursor))
        self.btn_fly.clicked.connect(self.toggle_fly_mode) 
        camera_layout.addWidget(self.btn_fly)
        
        control_layout.addWidget(camera_group)

        info_group = QGroupBox("モデル情報")
        info_layout = QVBoxLayout(info_group)
        self.lbl_stats = QLabel("OBJファイルをドロップしてください\n\n💡 F2キー：スクリーンショット保存")
        self.lbl_stats.setStyleSheet("color: #2980B9; font-weight: bold;")
        info_layout.addWidget(self.lbl_stats)
        control_layout.addWidget(info_group)

        controls_group = QGroupBox("使い方・操作方法")
        controls_layout = QVBoxLayout(controls_group)
        self.lbl_controls = QLabel(
            "【基本的な使い方】\n"
            "1. 画面内にOBJファイルをドラッグ\n"
            "2. 表示モードから各種切り替え\n"
            "3. スライダーで質感を調整\n"
            "4. フライトモードでモデル内を探索\n\n"
            "【カメラ操作 (通常)】\n"
            "・左ドラッグ：モデルを中心に回転\n"
            "・中ドラッグ：平行移動\n"
            "・Shift+WASD：簡易移動\n\n"
            "【ショートカット】\n"
            "・F2キー：デスクトップにスクショ保存"
        )
        self.lbl_controls.setStyleSheet("color: #7F8C8D; margin-top: 5px; font-size: 11px;")
        controls_layout.addWidget(self.lbl_controls)
        control_layout.addWidget(controls_group)
        
        control_layout.addStretch()

        # --- ショートカットキーの登録 ---
        QShortcut(QKeySequence("F"), self).activated.connect(self.focus_camera)
        QShortcut(QKeySequence("R"), self).activated.connect(self.reset_camera_angle)
        # ★追加: F2キーでのスクリーンショット撮影ショートカット
        QShortcut(QKeySequence(Qt.Key_F2), self).activated.connect(self.take_screenshot)

        self.plotter.iren.add_observer("InteractionEvent", self.lock_camera_up)
        self.plotter.interactor.installEventFilter(self)

        self.plotter.add_axes()
        self.actor = None
        self.mesh = None

        self.update_light1()
        self.update_light1_pos() 
        self.update_light2()
        self.update_light3()

    # ★追加: F2キーが押された時のスクリーンショット処理
    def take_screenshot(self):
        # デスクトップのパスを自動取得
        desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")
        now_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"3DViewer_Screenshot_{now_str}.png"
        save_path = os.path.join(desktop_path, filename)
        
        try:
            # PyVistaの標準機能でキャンバスを描画通りに保存
            self.plotter.screenshot(save_path)
            
            # 通常モード時のパネルへの一時的な成功通知
            orig_text = self.lbl_stats.text()
            self.lbl_stats.setText(f"📸 スクショ保存完了！\n{filename}")
            # 3秒後に元のテキストに戻す
            QTimer.singleShot(3000, lambda t=orig_text: self.lbl_stats.setText(t))
            
            # フライトモード中のオーバーレイ通知への追加
            if self.is_fly_mode and self.mouse_locked:
                orig_overlay = self.lbl_fly_overlay.text()
                self.lbl_fly_overlay.setText(orig_overlay + f"\n\n📸 スクショ保存完了:\n{filename}")
                self.lbl_fly_overlay.adjustSize()
                QTimer.singleShot(3000, lambda o=orig_overlay: (self.lbl_fly_overlay.setText(o), self.lbl_fly_overlay.adjustSize()) if self.is_fly_mode else None)
                
        except Exception as e:
            print(f"Screenshot Error: {e}")
            self.lbl_stats.setText(f"スクショ失敗:\n{e}")

    def reset_lights_to_default(self):
        self._apply_loaded_light(self.btn_l1, self.sld_l1, {"color": "#FFFFFF", "intensity": 80})
        self.sld_l1_azi.setValue(45)
        self.sld_l1_ele.setValue(45)
        
        self._apply_loaded_light(self.btn_l2, self.sld_l2, {"color": "#FFFFFF", "intensity": 40})
        self._apply_loaded_light(self.btn_l3, self.sld_l3, {"color": "#FFFFFF", "intensity": 20})
        
        self.ambient_color = QColor("#FFFFFF")
        self.btn_amb.setStyleSheet(f"background-color: {self.ambient_color.name()}; border: 1px solid #BDC3C7; border-radius: 12px;")
        self.sld_amb.setValue(30)
        
        self.update_light1()
        self.update_light1_pos()
        self.update_light2()
        self.update_light3()
        self.apply_ambient_settings()

    def update_light1_pos(self):
        azi = np.radians(self.sld_l1_azi.value())
        ele = np.radians(self.sld_l1_ele.value())
        r = 100.0
        x = r * np.cos(ele) * np.sin(azi)
        y = r * np.sin(ele)
        z = r * np.cos(ele) * np.cos(azi)
        self.lights["light1"].position = (x, y, z)
        self.lights["light1"].focal_point = (0, 0, 0)
        self.plotter.render()

    def eventFilter(self, obj, event):
        if obj == self.plotter.interactor:
            if self.is_fly_mode:
                if not self.mouse_locked:
                    if event.type() == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
                        self.mouse_locked = True
                        self.plotter.interactor.setFocus()
                        self.plotter.interactor.setCursor(Qt.BlankCursor)
                        center = self.plotter.interactor.mapToGlobal(self.plotter.interactor.rect().center())
                        QCursor.setPos(center)
                        self.lbl_fly_overlay.setText("🚁 フライトモード作動中\n\nマウス：視点移動\n[W][A][S][D]：移動\n[Space]：上昇 / [Shift]：下降\n[Ctrl]：ダッシュ (高速移動)\n\n【 ESCキーで一時停止 】")
                        self.lbl_fly_overlay.adjustSize()
                        return True
                    elif event.type() == QEvent.KeyPress and event.key() == Qt.Key_Escape:
                        self.exit_fly_mode()
                        return True
                    
                    if event.type() in [QEvent.KeyPress, QEvent.KeyRelease, QEvent.MouseMove, QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick, QEvent.Wheel]:
                        return True
                    return False

                else:
                    if event.type() == QEvent.KeyPress:
                        key = event.key()
                        if key == Qt.Key_Escape:
                            self.mouse_locked = False
                            self.plotter.interactor.unsetCursor()
                            self.lbl_fly_overlay.setText("🚁 フライトモード (一時停止中)\n\n画面をクリックして操作再開\n\n【 もう一度 ESC で完全終了 】")
                            self.lbl_fly_overlay.adjustSize()
                            for k in self.keys: self.keys[k] = False
                            return True
                        elif key in self.keys:
                            self.keys[key] = True
                            return True
                    elif event.type() == QEvent.KeyRelease:
                        key = event.key()
                        if key in self.keys:
                            self.keys[key] = False
                            return True
                    elif event.type() == QEvent.MouseMove:
                        center = self.plotter.interactor.mapToGlobal(self.plotter.interactor.rect().center())
                        dx = event.globalPos().x() - center.x()
                        dy = event.globalPos().y() - center.y()
                        if dx != 0 or dy != 0:
                            sensitivity = 0.15
                            self.yaw -= dx * sensitivity
                            self.pitch -= dy * sensitivity
                            self.pitch = max(-89.0, min(89.0, self.pitch))
                            QCursor.setPos(center)
                        return True
                    elif event.type() in [QEvent.MouseButtonPress, QEvent.MouseButtonRelease, QEvent.MouseButtonDblClick, QEvent.Wheel]:
                        return True
                    return False
            else:
                if event.type() == QEvent.KeyPress and (event.modifiers() & Qt.ShiftModifier):
                    key = event.key()
                    fps_keys = [Qt.Key_W, Qt.Key_A, Qt.Key_S, Qt.Key_D, Qt.Key_Q, Qt.Key_Space]
                    if key in fps_keys:
                        self.handle_fps_move_legacy(key)
                        return True
                elif event.type() == QEvent.MouseButtonPress and (event.modifiers() & Qt.ShiftModifier):
                    self.is_fps_looking = True
                    self.last_mouse_pos = event.pos()
                    return True 
                elif event.type() == QEvent.MouseButtonRelease and hasattr(self, 'is_fps_looking') and self.is_fps_looking:
                    self.is_fps_looking = False
                    return True
                elif event.type() == QEvent.MouseMove and hasattr(self, 'is_fps_looking') and self.is_fps_looking:
                    pos = event.pos()
                    dx = pos.x() - self.last_mouse_pos.x()
                    dy = pos.y() - self.last_mouse_pos.y()
                    self.last_mouse_pos = pos
                    self.handle_fps_look_legacy(dx, dy)
                    return True

        return super().eventFilter(obj, event)

    def toggle_fly_mode(self):
        if self.plotter.renderer.GetActors().GetNumberOfItems() == 0:
            QMessageBox.warning(self, "エラー", "先にOBJファイルを読み込んでください。")
            return
            
        self.is_fly_mode = True
        self.mouse_locked = False
        for k in self.keys: self.keys[k] = False 
        
        cam = self.plotter.camera
        pos = np.array(cam.position)
        foc = np.array(cam.focal_point)
        forward = foc - pos
        dist = np.linalg.norm(forward)
        if dist > 0:
            forward = forward / dist
            self.yaw = np.degrees(np.arctan2(-forward[0], -forward[2]))
            self.pitch = np.degrees(np.arcsin(forward[1]))
            
        self.plotter.interactor.setMouseTracking(True)
        self.lbl_fly_overlay.setText("🚁 フライトモード\n\n画面をクリックして操作開始\n\n【 ESCキーで完全終了 】")
        self.lbl_fly_overlay.move(20, 20)
        self.lbl_fly_overlay.show()
        self.fly_timer.start(16)

    def exit_fly_mode(self):
        self.is_fly_mode = False
        self.mouse_locked = False
        self.plotter.interactor.unsetCursor()
        self.lbl_fly_overlay.hide()
        self.fly_timer.stop()
        for k in self.keys:
            self.keys[k] = False

    def fly_tick(self):
        if not self.is_fly_mode or not self.mouse_locked: return
        
        cam = self.plotter.camera
        yaw_rad = np.radians(self.yaw)
        pitch_rad = np.radians(self.pitch)
        
        look_dir = np.array([
            -np.sin(yaw_rad) * np.cos(pitch_rad),
            np.sin(pitch_rad),
            -np.cos(yaw_rad) * np.cos(pitch_rad)
        ])
        right = np.array([np.cos(yaw_rad), 0.0, -np.sin(yaw_rad)])
        
        bounds = self.plotter.renderer.ComputeVisiblePropBounds()
        scale = 1.0
        if bounds and len(bounds) == 6:
            length = np.sqrt((bounds[1]-bounds[0])**2 + (bounds[3]-bounds[2])**2 + (bounds[5]-bounds[4])**2)
            if length > 0: scale = length / 100.0
            
        is_shift = self.keys.get(Qt.Key_Shift, False)
        is_ctrl = self.keys.get(Qt.Key_Control, False)
        
        speed_multiplier = 3.0 if is_ctrl else 1.0
        fly_speed = 0.4 * scale * speed_multiplier
        
        move_vec = np.zeros(3)
        if self.keys[Qt.Key_W]: move_vec += look_dir
        if self.keys[Qt.Key_S]: move_vec -= look_dir
        if self.keys[Qt.Key_A]: move_vec -= right
        if self.keys[Qt.Key_D]: move_vec += right
        if self.keys[Qt.Key_Space]: move_vec += np.array([0.0, 1.0, 0.0])
        if is_shift: move_vec += np.array([0.0, -1.0, 0.0]) 
        if self.keys.get(Qt.Key_Q, False): move_vec += np.array([0.0, -1.0, 0.0]) 
        
        pos = np.array(cam.position)
        if np.linalg.norm(move_vec) > 0:
            move_vec = (move_vec / np.linalg.norm(move_vec)) * fly_speed
            pos += move_vec
            
        cam.position = tuple(pos)
        cam.focal_point = tuple(pos + look_dir * max(1.0, scale * 100.0))
        cam.up = (0.0, 1.0, 0.0) 
        self.plotter.render()

    def handle_fps_move_legacy(self, key):
        if self.plotter.renderer.GetActors().GetNumberOfItems() == 0: return
        cam = self.plotter.camera
        pos = np.array(cam.position)
        foc = np.array(cam.focal_point)
        up = np.array(cam.up)
        forward = foc - pos
        norm = np.linalg.norm(forward)
        if norm == 0: return
        forward = forward / norm
        right = np.cross(forward, up)
        right_norm = np.linalg.norm(right)
        if right_norm != 0: right = right / right_norm
        step = norm * 0.03
        move = np.zeros(3)
        if key == Qt.Key_W: move = forward * step
        elif key == Qt.Key_S: move = -forward * step
        elif key == Qt.Key_A: move = -right * step
        elif key == Qt.Key_D: move = right * step
        elif key == Qt.Key_Space: move = up * step
        elif key == Qt.Key_Q: move = -up * step
        if np.linalg.norm(move) > 0:
            cam.position = tuple(pos + move)
            cam.focal_point = tuple(foc + move)
            self.plotter.render()

    def handle_fps_look_legacy(self, dx, dy):
        cam = self.plotter.camera
        sensitivity = 0.15
        cam.Yaw(-dx * sensitivity)
        cam.Pitch(dy * sensitivity)
        cam.OrthogonalizeViewUp()
        self.plotter.render()

    def check_ffmpeg(self):
        if not shutil.which('ffmpeg'):
            msg = QMessageBox(self)
            msg.setWindowTitle("FFmpeg のインストールが必要です")
            msg.setIcon(QMessageBox.Warning)
            msg.setText("動画出力機能を利用するには、「FFmpeg」が必要です。")
            msg.setInformativeText("コマンドプロンプトで以下を実行してください。\n\nwinget install ffmpeg\n\nPC再起動後に有効になります。")
            msg.exec()
            return False
        return True

    def save_settings(self):
        file_path, _ = QFileDialog.getSaveFileName(self, "設定を保存", "", "JSON Files (*.json)")
        if not file_path: return
        settings = {
            "light1": {
                "color": self.btn_l1.color_data.name(), 
                "intensity": self.sld_l1.value(),
                "azi": self.sld_l1_azi.value(),
                "ele": self.sld_l1_ele.value()
            },
            "light2": {"color": self.btn_l2.color_data.name(), "intensity": self.sld_l2.value()},
            "light3": {"color": self.btn_l3.color_data.name(), "intensity": self.sld_l3.value()},
            "ambient": {"color": self.ambient_color.name(), "intensity": self.sld_amb.value()},
            "background": {"color": self.bg_color.name()},
            "material": {
                "lighting": self.chk_lighting.isChecked(),
                "diffuse": self.sld_diffuse.value(),
                "specular": self.sld_specular.value(),
                "specular_power": self.sld_spec_power.value()
            },
            "show_grid": self.chk_grid.isChecked(),
            "show_axes": self.chk_axes.isChecked(),
            "show_edges": self.chk_edges.isChecked()
        }
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(settings, f, indent=4)
        except Exception as e:
            print(f"Save Error: {e}")

    def load_settings(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "設定を読み込み", "", "JSON Files (*.json)")
        if not file_path: return
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                settings = json.load(f)
            
            self._apply_loaded_light(self.btn_l1, self.sld_l1, settings.get("light1", {}))
            if "azi" in settings.get("light1", {}):
                self.sld_l1_azi.setValue(settings["light1"]["azi"])
                self.sld_l1_ele.setValue(settings["light1"]["ele"])
                
            self._apply_loaded_light(self.btn_l2, self.sld_l2, settings.get("light2", {}))
            self._apply_loaded_light(self.btn_l3, self.sld_l3, settings.get("light3", {}))
            
            if "ambient" in settings:
                self.ambient_color = QColor(settings["ambient"]["color"])
                self.btn_amb.setStyleSheet(f"background-color: {self.ambient_color.name()}; border: 1px solid #BDC3C7; border-radius: 12px;")
                self.sld_amb.setValue(settings["ambient"]["intensity"])
                
            if "background" in settings:
                self.bg_color = QColor(settings["background"]["color"])
                self.btn_bg.setStyleSheet(f"background-color: {self.bg_color.name()}; border: 1px solid #BDC3C7; border-radius: 12px;")
                self.plotter.set_background(self.bg_color.name())

            if "material" in settings:
                self.chk_lighting.setChecked(settings["material"].get("lighting", True))
                self.sld_diffuse.setValue(settings["material"].get("diffuse", 85))
                self.sld_specular.setValue(settings["material"].get("specular", 30))
                self.sld_spec_power.setValue(settings["material"].get("specular_power", 30))

            if "show_grid" in settings:
                self.chk_grid.setChecked(settings["show_grid"])
            if "show_axes" in settings:
                self.chk_axes.setChecked(settings["show_axes"])
            if "show_edges" in settings:
                self.chk_edges.setChecked(settings["show_edges"])
            
            self.update_light1()
            self.update_light1_pos()
            self.update_light2()
            self.update_light3()
            self.apply_ambient_settings()
            self.apply_material_settings()
        except Exception as e:
            print(f"Load Error: {e}")

    def _apply_loaded_light(self, btn, sld, data):
        if not data: return
        color = QColor(data.get("color", "#FFFFFF"))
        intensity = data.get("intensity", 50)
        btn.color_data = color
        btn.setStyleSheet(f"background-color: {color.name()}; border: 1px solid #BDC3C7; border-radius: 12px;")
        sld.setValue(intensity)

    def create_light_control(self, parent_layout, label_text, init_hex, init_val, update_callback):
        parent_layout.addWidget(QLabel(label_text))
        row = QHBoxLayout()
        btn = QPushButton()
        btn.setFixedSize(24, 24)
        btn.setCursor(QCursor(Qt.PointingHandCursor))
        btn.setStyleSheet(f"background-color: {init_hex}; border: 1px solid #BDC3C7; border-radius: 12px;")
        btn.color_data = QColor(init_hex) 
        btn.clicked.connect(lambda: self.pick_light_color(btn, update_callback))
        sld = QSlider(Qt.Horizontal)
        sld.setRange(0, 100)
        sld.setValue(init_val)
        sld.valueChanged.connect(update_callback)
        row.addWidget(btn)
        row.addWidget(sld)
        parent_layout.addLayout(row)
        return btn, sld

    def pick_light_color(self, btn, update_callback):
        color = QColorDialog.getColor(btn.color_data, self, "ライトの色を選択")
        if color.isValid():
            btn.color_data = color
            btn.setStyleSheet(f"background-color: {color.name()}; border: 1px solid #BDC3C7; border-radius: 12px;")
            update_callback()

    def pick_ambient_color(self):
        color = QColorDialog.getColor(self.ambient_color, self, "環境光の色を選択")
        if color.isValid():
            self.ambient_color = color
            self.btn_amb.setStyleSheet(f"background-color: {color.name()}; border: 1px solid #BDC3C7; border-radius: 12px;")
            self.apply_ambient_settings()

    def pick_bg_color(self):
        color = QColorDialog.getColor(self.bg_color, self, "背景色を選択")
        if color.isValid():
            self.bg_color = color
            self.btn_bg.setStyleSheet(f"background-color: {color.name()}; border: 1px solid #BDC3C7; border-radius: 12px;")
            self.plotter.set_background(color.name())
            self.plotter.render()

    def update_light1(self):
        c = self.btn_l1.color_data.getRgbF()
        self.lights["light1"].color = (c[0], c[1], c[2])
        self.lights["light1"].intensity = self.sld_l1.value() / 100.0
        self.plotter.render()

    def update_light2(self):
        c = self.btn_l2.color_data.getRgbF()
        self.lights["light2"].color = (c[0], c[1], c[2])
        self.lights["light2"].intensity = self.sld_l2.value() / 100.0
        self.plotter.render()

    def update_light3(self):
        c = self.btn_l3.color_data.getRgbF()
        self.lights["light3"].color = (c[0], c[1], c[2])
        self.lights["light3"].intensity = self.sld_l3.value() / 100.0
        self.plotter.render()

    def apply_ambient_settings(self):
        actors = self.plotter.renderer.GetActors()
        actors.InitTraversal()
        actor = actors.GetNextItem()
        r, g, b = self.ambient_color.getRgbF()[:3]
        intensity = self.sld_amb.value() / 100.0
        
        while actor:
            prop = actor.GetProperty()
            if prop.GetLighting():
                prop.SetAmbientColor(r, g, b)
                prop.SetAmbient(intensity)
            actor = actors.GetNextItem()
        self.plotter.render()

    def apply_material_settings(self):
        diffuse_val = self.sld_diffuse.value() / 100.0
        specular_val = self.sld_specular.value() / 100.0
        specular_power_val = self.sld_spec_power.value()

        actors = self.plotter.renderer.GetActors()
        actors.InitTraversal()
        actor = actors.GetNextItem()
        
        while actor:
            prop = actor.GetProperty()
            if prop.GetLighting():
                prop.SetDiffuse(diffuse_val)
                prop.SetSpecular(specular_val)
                prop.SetSpecularPower(specular_power_val)
            actor = actors.GetNextItem()
        self.plotter.render()

    def update_render_style(self):
        idx = self.combo_style.currentIndex()
        actors = self.plotter.renderer.GetActors()
        actors.InitTraversal()
        actor = actors.GetNextItem()
        while actor:
            prop = actor.GetProperty()
            if idx == 0:   
                prop.SetRepresentationToSurface()
            elif idx == 1: 
                prop.SetRepresentationToWireframe()
            elif idx == 2: 
                prop.SetRepresentationToPoints()
                prop.SetPointSize(4)
            actor = actors.GetNextItem()
        self.plotter.render()

    def toggle_grid(self):
        if self.chk_grid.isChecked():
            self.plotter.show_grid(color="#888888")
        else:
            self.plotter.remove_bounds_axes()
        self.plotter.render()

    def toggle_axes(self):
        if self.chk_axes.isChecked():
            self.plotter.show_axes()
        else:
            self.plotter.hide_axes()
        self.plotter.render()

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        for url in event.mimeData().urls():
            file_path = url.toLocalFile()
            if file_path.lower().endswith('.obj'):
                self.start_loading_model(file_path)
                break

    def get_safe_mtl(self, obj_path, original_mtl_path):
        dir_path = os.path.dirname(obj_path)
        backup_mtl_path = original_mtl_path + ".bak"
        if not os.path.exists(backup_mtl_path):
            shutil.copy2(original_mtl_path, backup_mtl_path)

        texture_tags = ['map_Kd', 'map_Ks', 'map_Ka', 'map_Bump', 'bump', 'refl', 'map_Ns', 'map_d']
        encodings = ['utf-8', 'shift_jis', 'cp932', 'euc_jp']
        target_enc = 'utf-8'
        lines = None
        
        for enc in encodings:
            try:
                with open(backup_mtl_path, 'r', encoding=enc) as f:
                    lines = f.readlines()
                target_enc = enc
                break
            except UnicodeDecodeError:
                continue
        
        if lines is None:
            with open(backup_mtl_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
            target_enc = 'utf-8'

        def find_file_in_subdirs(filename, search_dir):
            for root, dirs, files in os.walk(search_dir):
                if filename in files:
                    rel_path = os.path.relpath(os.path.join(root, filename), search_dir)
                    return rel_path.replace('\\', '/')
            return None

        safe_lines = []
        found_textures = set()

        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith('#'):
                safe_lines.append(line)
                continue
            
            if stripped.startswith('newmtl '):
                safe_lines.append(line)
                safe_lines.append("d 1.0\n")       
                safe_lines.append("Tr 0.0\n")      
                safe_lines.append("illum 2\n")     
                continue
            
            if stripped.startswith(('d ', 'Tr ', 'illum ')):
                safe_lines.append(f"# [Auto-Fixed: Ignored] {line}")
                continue

            parts = stripped.split(maxsplit=1)
            if len(parts) > 1 and parts[0] in texture_tags:
                tex_path_raw = parts[1].strip().replace('\\', '/')
                tex_filepath = os.path.join(dir_path, tex_path_raw)
                
                if os.path.exists(tex_filepath):
                    safe_lines.append(f"{parts[0]} {tex_path_raw}\n")
                    found_textures.add(tex_path_raw)
                else:
                    filename_only = os.path.basename(tex_path_raw)
                    found_rel_path = find_file_in_subdirs(filename_only, dir_path)
                    
                    if found_rel_path:
                        safe_lines.append(f"{parts[0]} {found_rel_path}\n")
                        found_textures.add(found_rel_path)
                    else:
                        safe_lines.append(f"# [Auto-Fixed: Not Found] {line}")
                continue
                    
            safe_lines.append(line)

        with open(original_mtl_path, 'w', encoding=target_enc) as f:
            f.writelines(safe_lines)
            
        return original_mtl_path

    def start_loading_model(self, file_path):
        self.current_file_path = file_path
        self.setAcceptDrops(False)
        self.progress = QProgressDialog("3Dモデルを読み込んでいます...\n(大規模なモデルは時間がかかる場合があります)", None, 0, 0, self)
        self.progress.setWindowTitle("Loading")
        self.progress.setWindowModality(Qt.WindowModal)
        self.progress.setCancelButton(None) 
        self.progress.show()

        self.loader_thread = ModelLoaderThread(file_path, self.get_safe_mtl)
        self.loader_thread.finished_signal.connect(self.on_load_finished)
        self.loader_thread.error_signal.connect(self.on_load_error)
        self.loader_thread.progress_signal.connect(self.progress.setLabelText)
        self.loader_thread.start()

    def on_load_finished(self, result_data, has_mtl, safe_mtl_path, file_path):
        self.plotter.clear_actors()
        self.actor = None
        
        self.mesh = result_data.get('mesh')
        self.has_normals = result_data.get('has_normals', True)
        self.current_safe_mtl_path = safe_mtl_path 
        
        current_mode = self.combo_render_mode.currentIndex()
        loaded_with_mtl = False
        self.actor_states = {}

        if has_mtl:
            self.current_loaded_base = "importer"
            try:
                self.progress.setLabelText("グラフィックボードにデータを一括転送中...\n\n※巨大なモデルの場合、一時的にアプリが「応答なし」になり、\nアニメーションが停止することがありますが、\n裏で正常に読み込み処理が行われています。そのままお待ちください。")
                QApplication.processEvents()

                importer = vtk.vtkOBJImporter()
                importer.SetFileName(file_path)
                if safe_mtl_path and hasattr(importer, "SetFileNameMTL"):
                    importer.SetFileNameMTL(safe_mtl_path)
                importer.SetTexturePath(os.path.dirname(file_path))
                importer.SetRenderWindow(self.plotter.render_window)
                importer.Update() 
                
                actors = self.plotter.renderer.GetActors()
                actors.InitTraversal()
                loaded_actor = actors.GetNextItem()
                
                count = 0
                total_points = 0
                total_cells = 0
                
                while loaded_actor:
                    count += 1
                    if count % 50 == 0:
                        self.progress.setLabelText(f"マテリアルをGPUに転送中...\n({count} 個完了)")
                        QApplication.processEvents()

                    mapper = loaded_actor.GetMapper()
                    if mapper:
                        mapper.Update() 
                        dataset = mapper.GetInput()
                        if dataset:
                            total_points += dataset.GetNumberOfPoints()
                            total_cells += dataset.GetNumberOfCells()

                    prop = loaded_actor.GetProperty()
                    prop.SetOpacity(1.0)
                    prop.SetBackfaceCulling(False)
                    prop.SetFrontfaceCulling(False)
                    
                    tex = loaded_actor.GetTexture()
                    orig_color = prop.GetDiffuseColor()
                    self.actor_states[loaded_actor] = {'texture': tex, 'orig_color': orig_color}
                    
                    prop.SetLighting(self.chk_lighting.isChecked()) 
                    if not self.chk_lighting.isChecked():
                        prop.SetAmbient(1.0)
                        prop.SetDiffuse(0.0)
                    
                    loaded_actor = actors.GetNextItem()

                if self.plotter.renderer.GetActors().GetNumberOfItems() > 0:
                    loaded_with_mtl = True
                    status_str = "マテリアルあり"
                    if current_mode == 0: status_str = "単色表示 (高速)"
                    elif current_mode == 2: status_str = "面の向き (高速)"
                    self.lbl_stats.setText(f"状態: {status_str}\nパーツ数: {count:,} 個\n頂点数: {total_points:,}\nポリゴン: {total_cells:,}")
                else:
                    print("[Warning] vtkOBJImporterは実行されましたがアクターが生成されませんでした。")
            except Exception as e:
                print(f"[Error] vtkOBJImporter実行時エラー: {e}")

        if not loaded_with_mtl and self.mesh:
            self.current_loaded_base = "pyvista"
            try:
                display_mesh = self.mesh.copy()
                
                if current_mode == 2:
                    if self.has_normals:
                        front_color = "#3c78d8"
                        back_color = (204/255, 65/255, 37/255)
                        status_str = "面の向き（表裏法線）"
                    else:
                        front_color = "#000000"
                        back_color = (0.0, 0.0, 0.0)
                        status_str = "面の向き（法線なしのため黒色表示）"
                else:
                    front_color = "#CCCCCC"
                    back_color = (0.8, 0.8, 0.8)
                    status_str = "単色表示" if current_mode == 0 else "マテリアル読込失敗（単色）"

                self.actor = self.plotter.add_mesh(
                    display_mesh, 
                    color=front_color,
                    smooth_shading=False
                )
                back_prop = vtk.vtkProperty()
                if isinstance(back_color, tuple):
                    back_prop.SetColor(*back_color)
                else:
                    back_prop.SetColor(0.8, 0.8, 0.8)
                self.actor.SetBackfaceProperty(back_prop)
                
                self.update_ui_info(status_str)
                
            except Exception as e:
                self.lbl_stats.setText(f"エラー:\n{str(e)}")

        try:
            self.update_render_style()
            self.reset_camera_angle()
            self.plotter.renderer.ResetCameraClippingRange()
            self.update_live_properties()
            
        except Exception as e:
            print(f"[Error] 事後処理エラー: {e}")

        self.progress.close()
        self.setAcceptDrops(True)

    def on_load_error(self, err_msg):
        self.lbl_stats.setText(f"読み込みエラー:\n{err_msg}")
        self.progress.close()
        self.setAcceptDrops(True)

    def update_ui_info(self, status):
        if self.mesh:
            pts = getattr(self.mesh, 'n_points', 0)
            cells = getattr(self.mesh, 'n_cells', 0)
            if pts == 0 and hasattr(self.mesh, 'n_blocks'):
                 pts = sum(b.n_points for b in self.mesh if b is not None)
                 cells = sum(b.n_cells for b in self.mesh if b is not None)
                 
            self.lbl_stats.setText(f"状態: {status}\nパーツ数: 1 個\n頂点数: {pts:,}\nポリゴン: {cells:,}")

    def get_model_center(self):
        bounds = self.plotter.renderer.ComputeVisiblePropBounds()
        if bounds and len(bounds) == 6:
            return ((bounds[0]+bounds[1])/2, (bounds[2]+bounds[3])/2, (bounds[4]+bounds[5])/2)
        return (0, 0, 0)

    def focus_camera(self):
        if self.plotter.renderer.GetActors().GetNumberOfItems() > 0:
            self.plotter.camera.focal_point = self.get_model_center()
            self.plotter.reset_camera()
            self.plotter.render()

    def reset_camera_angle(self):
        if self.plotter.renderer.GetActors().GetNumberOfItems() > 0:
            c = self.get_model_center()
            self.plotter.camera.focal_point = c
            self.plotter.camera.position = (c[0] + 1.0, c[1] + 1.0, c[2] + 1.5)
        self.plotter.camera.up = (0, 1, 0)
        self.plotter.reset_camera()
        self.plotter.render()

    def lock_camera_up(self, caller, event):
        self.plotter.camera.up = (0, 1, 0)

    def export_turntable_video(self):
        if self.plotter.renderer.GetActors().GetNumberOfItems() == 0:
            return

        if not self.check_ffmpeg():
            return

        file_path, _ = QFileDialog.getSaveFileName(self, "動画を保存", "turntable_1080p.mp4", "MP4 Files (*.mp4)")
        if not file_path:
            return

        progress = QProgressDialog("フルHD動画を高速レンダリング中...", "キャンセル", 0, 360, self)
        progress.setWindowTitle("Exporting Full HD Video")
        progress.setWindowModality(Qt.WindowModal)
        progress.show()

        try:
            writer = imageio.get_writer(file_path, fps=30, macro_block_size=8, quality=9)
            
            off_plotter = pv.Plotter(off_screen=True, window_size=(1920, 1080))
            off_plotter.set_background(self.bg_color.name())
            
            actors = self.plotter.renderer.GetActors()
            actors.InitTraversal()
            actor = actors.GetNextItem()
            while actor:
                off_plotter.renderer.AddActor(actor)
                actor = actors.GetNextItem()
                
            off_plotter.remove_all_lights()
            lights = self.plotter.renderer.GetLights()
            lights.InitTraversal()
            light = lights.GetNextItem()
            while light:
                off_plotter.renderer.AddLight(light)
                light = lights.GetNextItem()
                
            off_plotter.camera.position = self.plotter.camera.position
            off_plotter.camera.focal_point = self.plotter.camera.focal_point
            off_plotter.camera.up = self.plotter.camera.up
            off_plotter.camera.azimuth = self.plotter.camera.azimuth
            off_plotter.camera.elevation = self.plotter.camera.elevation

            off_plotter.show(auto_close=False)

            for i in range(360):
                if progress.wasCanceled():
                    break
                
                off_plotter.camera.azimuth += 1
                off_plotter.render()
                
                frame = off_plotter.image
                writer.append_data(frame)
                
                progress.setValue(i + 1)
                QApplication.processEvents()
                
        except Exception as e:
            self.lbl_stats.setText(f"動画出力エラー:\n{str(e)}")
        finally:
            if 'writer' in locals():
                writer.close()
            if 'off_plotter' in locals():
                off_plotter.close()
            progress.close()
            
    def on_mode_changed(self):
        if not self.current_file_path:
            return
        self.update_live_properties()

    def update_live_properties(self):
        if not self.plotter.renderer.GetActors():
            return
            
        target_mode = self.combo_render_mode.currentIndex()
        show_edges = self.chk_edges.isChecked()
        flip_normals = self.chk_flip_normals.isChecked()
        lighting_enabled = self.chk_lighting.isChecked()

        actors = self.plotter.renderer.GetActors()
        actors.InitTraversal()
        actor = actors.GetNextItem()
        
        while actor:
            prop = actor.GetProperty()
            
            prop.SetEdgeVisibility(show_edges)
            if show_edges:
                prop.SetEdgeColor(0.6, 0.6, 0.6)

            prop.SetLighting(lighting_enabled)
            if not lighting_enabled:
                prop.SetAmbient(1.0)
                prop.SetDiffuse(0.0)

            if self.current_loaded_base == "importer":
                state = self.actor_states.get(actor)
                if state:
                    if target_mode == 0:
                        actor.SetTexture(None)
                        prop.SetColor(0.8, 0.8, 0.8)
                        actor.SetBackfaceProperty(None) 
                    elif target_mode == 1:
                        actor.SetTexture(state['texture'])
                        if state['texture']:
                            prop.SetColor(1.0, 1.0, 1.0)
                        else:
                            orig = state['orig_color']
                            if orig[0] > 0.95 and orig[1] > 0.95 and orig[2] > 0.95:
                                prop.SetColor(0.8, 0.8, 0.8)
                            else:
                                prop.SetColor(*orig)
                        actor.SetBackfaceProperty(None) 
                    elif target_mode == 2:
                        actor.SetTexture(None)
                        if getattr(self, 'has_normals', True):
                            if flip_normals:
                                prop.SetColor(204/255, 65/255, 37/255) 
                                if not actor.GetBackfaceProperty():
                                    actor.SetBackfaceProperty(vtk.vtkProperty())
                                actor.GetBackfaceProperty().SetColor(60/255, 120/255, 216/255) 
                            else:
                                prop.SetColor(60/255, 120/255, 216/255) 
                                if not actor.GetBackfaceProperty():
                                    actor.SetBackfaceProperty(vtk.vtkProperty())
                                actor.GetBackfaceProperty().SetColor(204/255, 65/255, 37/255) 
                        else:
                            prop.SetColor(0.0, 0.0, 0.0) 
                            if not actor.GetBackfaceProperty():
                                actor.SetBackfaceProperty(vtk.vtkProperty())
                            actor.GetBackfaceProperty().SetColor(0.0, 0.0, 0.0) 
            
            if self.current_loaded_base == "pyvista" and actor == self.actor:
                if target_mode == 2:
                    if getattr(self, 'has_normals', True):
                        if flip_normals:
                            prop.SetColor(204/255, 65/255, 37/255) 
                            if not actor.GetBackfaceProperty():
                                actor.SetBackfaceProperty(vtk.vtkProperty())
                            actor.GetBackfaceProperty().SetColor(60/255, 120/255, 216/255) 
                        else:
                            prop.SetColor(60/255, 120/255, 216/255) 
                            if not actor.GetBackfaceProperty():
                                actor.SetBackfaceProperty(vtk.vtkProperty())
                            actor.GetBackfaceProperty().SetColor(204/255, 65/255, 37/255) 
                    else:
                        prop.SetColor(0.0, 0.0, 0.0) 
                        if not actor.GetBackfaceProperty():
                            actor.SetBackfaceProperty(vtk.vtkProperty())
                        actor.GetBackfaceProperty().SetColor(0.0, 0.0, 0.0) 
                else:
                    prop.SetColor(0.8, 0.8, 0.8) 
                    if not actor.GetBackfaceProperty():
                        actor.SetBackfaceProperty(vtk.vtkProperty())
                    actor.GetBackfaceProperty().SetColor(0.8, 0.8, 0.8) 

            actor = actors.GetNextItem()
            
        if lighting_enabled:
            self.apply_ambient_settings()
            self.apply_material_settings()

        self.plotter.render()

    def reload_current_model(self):
        if self.current_file_path:
            self.start_loading_model(self.current_file_path)

    def closeEvent(self, event):
        self.plotter.close()
        event.accept()

if __name__ == "__main__":
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "1"
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    
    app = QApplication(sys.argv)
    viewer = Research3DViewer()
    viewer.show()
    viewer.check_ffmpeg()
    sys.exit(app.exec())