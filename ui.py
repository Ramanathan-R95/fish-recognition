import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import threading
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image as PILImage, ImageOps
from inference_sdk import InferenceHTTPClient

from kivy.app import App
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.filechooser import FileChooserListView
from kivy.uix.popup import Popup
from kivy.uix.screenmanager import ScreenManager, Screen
from kivy.uix.scrollview import ScrollView
from kivy.uix.gridlayout import GridLayout
from kivy.graphics import Color, RoundedRectangle, Rectangle
from kivy.core.window import Window
from kivy.clock import mainthread


# -----------------------------
# Load Model (Freshness)
# -----------------------------
MODEL = load_model("model_freshness/keras_model.h5", compile=False)
CLASS_NAMES = open("model_freshness/labels.txt", "r").readlines()


def predictFreshness(path):
    image = PILImage.open(path).convert("RGB")
    image = ImageOps.fit(image, (224, 224), PILImage.Resampling.LANCZOS)
    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
    data = np.expand_dims(normalized_image_array, axis=0)
    prediction = MODEL.predict(data)
    index = np.argmax(prediction)
    class_name = CLASS_NAMES[index].strip()
    confidence = float(prediction[0][index])
    return class_name[2:].strip(), confidence


# -----------------------------
# Dummy species predictor
# -----------------------------
def predict_species(path):
    client = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com",
        api_key="jFVgcH2tm8iceE0PEKwn"
    )

    result = client.run_workflow(
        workspace_name="my-proj-csijm",
        workflow_id="detect-count-and-visualize-2",
        images={"image": path},
        use_cache=True
    )

    result = result[0]
    r = {}
    for i in result["predictions"]["predictions"]:
        name = i["class"]
        if name in r:
            r[name] += 1
        else:
            r[name] = 1
    print(r)
    return r


# -----------------------------
# Gradient Background (Dark Purple → White)
# -----------------------------
class PurpleGradient(FloatLayout):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        with self.canvas.before:
            for i in range(100):
                t = i / 100
                Color(0.2 + 0.3 * t, 0.1 + 0.3 * t, 0.3 + 0.7 * t, 1)
                Rectangle(pos=(0, Window.height * t),
                          size=(Window.width, Window.height / 100))


# -----------------------------
# Fancy Button with Hover Color Change
# -----------------------------
class FancyButton(Button):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.normal_color = (0.3, 0.1, 0.6, 1)
        self.hover_color = (0.8, 0.7, 1, 1)
        self.current_color = self.normal_color
        self.background_normal = ''
        self.background_down = ''
        self.background_color = (0, 0, 0, 0)
        self.color = (1, 1, 1, 1)
        self.is_hovered = False

        with self.canvas.before:
            Color(*self.current_color)
            self.rect = RoundedRectangle(pos=self.pos, size=self.size, radius=[25])

        self.bind(pos=self.update_rect, size=self.update_rect)
        Window.bind(mouse_pos=self.on_mouse_pos)

    def update_rect(self, *args):
        self.rect.pos = self.pos
        self.rect.size = self.size

    def on_mouse_pos(self, window, pos):
        if not self.get_root_window():
            return
        inside = self.collide_point(*self.to_widget(*pos))
        if inside and not self.is_hovered:
            self.is_hovered = True
            self.on_hover()
        elif not inside and self.is_hovered:
            self.is_hovered = False
            self.on_unhover()

    def on_hover(self):
        self.rect.radius = [28]
        self.change_color(self.hover_color)

    def on_unhover(self):
        self.rect.radius = [25]
        self.change_color(self.normal_color)

    def change_color(self, new_color):
        self.canvas.before.clear()
        with self.canvas.before:
            Color(*new_color)
            self.rect = RoundedRectangle(pos=self.pos, size=self.size, radius=self.rect.radius)


# -----------------------------
# Upload screen
# -----------------------------
def create_upload_screen(manager):
    layout = PurpleGradient()

    title = Label(text="Select an Image", font_size=38, bold=True,
                  color=(1, 1, 1, 1),
                  size_hint=(1, 0.2), pos_hint={"center_x": 0.5, "top": 0.95})

    choose_btn = FancyButton(text="Choose from Files", font_size=26,
                             size_hint=(0.6, 0.12),
                             pos_hint={"center_x": 0.5, "center_y": 0.45})

    def open_filechooser(instance):
        chooser = FileChooserListView(path='.', filters=['*.jpg', '*.png'])
        popup = Popup(title='Select Image', content=chooser, size_hint=(1, 1))

        def file_selected(_, selection, __):
            if selection:
                popup.dismiss()
                run_prediction_in_thread(manager, selection[0])

        chooser.bind(on_submit=file_selected)
        popup.open()

    choose_btn.bind(on_press=open_filechooser)

    back_btn = FancyButton(text="Back", font_size=24,
                           size_hint=(0.4, 0.1),
                           pos_hint={"center_x": 0.5, "center_y": 0.15})
    back_btn.bind(on_press=lambda x: setattr(manager, "current", "home"))

    layout.add_widget(title)
    layout.add_widget(choose_btn)
    layout.add_widget(back_btn)

    screen = Screen(name="upload")
    screen.add_widget(layout)
    return screen


# -----------------------------
# Freshness prediction threading
# -----------------------------
def run_prediction_in_thread(manager, img_path):
    popup = Popup(title="Processing...",
                  content=Label(text="Analyzing fish freshness...", font_size=26),
                  size_hint=(0.65, 0.55))
    popup.open()

    def worker():
        result, conf = predictFreshness(img_path)

        @mainthread
        def update_ui():
            popup.dismiss()
            show_result_screen(manager, img_path, result, conf)

        update_ui()

    threading.Thread(target=worker, daemon=True).start()


# -----------------------------
# Species prediction threading
# -----------------------------
def run_species_in_thread(manager, img_path):
    popup = Popup(title="Processing...",
                  content=Label(text="Identifying fish species...", font_size=26),
                  size_hint=(0.85, 0.65))
    popup.open()

    def worker():
        result_dict = predict_species(img_path)

        @mainthread
        def update_ui():
            popup.dismiss()
            show_species_dashboard(manager, img_path, result_dict)

        update_ui()

    threading.Thread(target=worker, daemon=True).start()


# -----------------------------
# Results screen (freshness)
# -----------------------------
def show_result_screen(manager, img_path, result, confidence):
    if manager.has_screen("result"):
        manager.remove_widget(manager.get_screen("result"))

    screen = Screen(name="result")
    layout = PurpleGradient()

    img_widget = Image(source=img_path, size_hint=(0.9, 0.5),
                       pos_hint={"center_x": 0.5, "top": 0.95},
                       allow_stretch=True, keep_ratio=True)

    title = Label(text=f"{result} ({confidence*100:.1f}%)", font_size=34, bold=True,
                  color=(1, 1, 1, 1),
                  pos_hint={"center_x": 0.5, "center_y": 0.4})

    if "fresh" in result.lower():
        desc_text = "Eyes are clear, gills are bright red, and flesh is firm "
    else:
        desc_text = "Eyes are cloudy, gills are dull brown, and flesh is soft"

    desc_label = Label(
        text=desc_text,
        font_size=28,
        color=(0.95, 0.9, 1, 1),
        halign="center",
        valign="middle",
        text_size=(Window.width * 0.8, None),
        size_hint=(None, None),
        pos_hint={"center_x": 0.5, "center_y": 0.32}
    )

    back_btn = FancyButton(text="Back to Home", size_hint=(0.5, 0.1),
                           pos_hint={"center_x": 0.5, "center_y": 0.1},
                           font_size=24)
    back_btn.bind(on_press=lambda x: setattr(manager, "current", "home"))

    layout.add_widget(img_widget)
    layout.add_widget(title)
    layout.add_widget(desc_label)
    layout.add_widget(back_btn)

    screen.add_widget(layout)
    manager.add_widget(screen)
    manager.current = "result"


# -----------------------------
# Species Dashboard
# -----------------------------
def show_species_dashboard(manager, img_path, result_dict):
    if manager.has_screen("species_result"):
        manager.remove_widget(manager.get_screen("species_result"))

    screen = Screen(name="species_result")
    layout = PurpleGradient()

    img_widget = Image(source=img_path, size_hint=(0.9, 0.35),
                       pos_hint={"center_x": 0.5, "top": 0.95},
                       allow_stretch=True, keep_ratio=True)

    title = Label(text="Detected Fish Species",
                  font_size=40, bold=True, color=(1, 1, 1, 1),
                  pos_hint={"center_x": 0.5, "center_y": 0.58})

    scroll = ScrollView(size_hint=(0.9, 0.38),
                        pos_hint={"center_x": 0.5, "center_y": 0.27})
    grid = GridLayout(cols=1, spacing=20, padding=10, size_hint_y=None)
    grid.bind(minimum_height=grid.setter('height'))

    for species, count in result_dict.items():
        card = FloatLayout(size_hint_y=None, height=150)
        with card.canvas.before:
            Color(0.05, 0.1, 0.4, 1)
            bg_rect = RoundedRectangle(pos=card.pos, size=card.size, radius=[20])

        def update_bg_rect(instance, value):
            bg_rect.pos = instance.pos
            bg_rect.size = instance.size

        card.bind(pos=update_bg_rect, size=update_bg_rect)

        name = Label(text=species, font_size=32, bold=True,
                     color=(1, 1, 1, 1),
                     size_hint=(1, None), height=50,
                     pos_hint={"center_x": 0.5, "center_y": 0.65})
        cnt = Label(text=f"Count: {count}", font_size=28, bold=True,
                    color=(1, 1, 1, 1),
                    size_hint=(1, None), height=50,
                    pos_hint={"center_x": 0.5, "center_y": 0.35})

        card.add_widget(name)
        card.add_widget(cnt)
        grid.add_widget(card)

    scroll.add_widget(grid)

    back_btn = FancyButton(text="Back to Home", size_hint=(0.5, 0.1),
                           pos_hint={"center_x": 0.5, "center_y": 0.08},
                           font_size=24)
    back_btn.bind(on_press=lambda x: setattr(manager, "current", "home"))

    layout.add_widget(img_widget)
    layout.add_widget(title)
    layout.add_widget(scroll)
    layout.add_widget(back_btn)

    screen.add_widget(layout)
    manager.add_widget(screen)
    manager.current = "species_result"


# -----------------------------
# Main App
# -----------------------------
class MainApp(App):
    def build(self):
        Window.size = (690, 1250)
        manager = ScreenManager()

        # === HOME SCREEN WITH BACKGROUND IMAGE ===
        home_layout = FloatLayout()
        bg_image = Image(
            source="images/croped_bg_2.jpeg",   # <-- your vertical background path
            allow_stretch=True,
            keep_ratio=False,
            size_hint=(1, 1),
            pos=(0, 0)
        )
        home_layout.add_widget(bg_image)

        logo = Image(source="images/logo1.png",
                     size_hint=(0.8, 0.6),
                     pos_hint={'center_x': 0.5, 'top': 1}
                     )

        desc = Label(text="AI powered fish recognition\nand freshness identification",
                     font_size='24sp', bold=True, color=(0,0, 0, 0),
                     size_hint=(None, None), pos=(295, 720))

        choose_label = Label(text="Choose an Analysis",
                             font_size='28sp', bold=True,
                             color=(0, 0, 0, 1),
                             size_hint=(None, None), pos=(290, 620))

        btn_fresh = FancyButton(text="Identify Freshness",
                                size_hint=(None, None),
                                size=(300, 85),
                                pos=(200, 540),
                                font_size="26sp")
        btn_fresh.bind(on_press=lambda x: setattr(manager, "current", "upload"))

        btn_reco = FancyButton(text="Identify Fish Species",
                               size_hint=(None, None),
                               size=(300, 85),
                               pos=(200, 390),
                               font_size="26sp")

        def open_species_chooser(instance):
            chooser = FileChooserListView(path='.', filters=['*.jpg', '*.png'])
            popup = Popup(title='Select Image', content=chooser, size_hint=(0.9, 0.9))

            def file_selected(_, selection, __):
                if selection:
                    popup.dismiss()
                    run_species_in_thread(manager, selection[0])

            chooser.bind(on_submit=file_selected)
            popup.open()

        btn_reco.bind(on_press=open_species_chooser)

        # Add all widgets on top of the background
        home_layout.add_widget(logo)
        home_layout.add_widget(desc)
        home_layout.add_widget(choose_label)
        home_layout.add_widget(btn_fresh)
        home_layout.add_widget(btn_reco)

        home_screen = Screen(name="home")
        home_screen.add_widget(home_layout)
        manager.add_widget(home_screen)
        manager.add_widget(create_upload_screen(manager))
        return manager


if __name__ == '__main__':
    MainApp().run()
