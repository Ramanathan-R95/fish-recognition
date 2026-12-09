import os
import threading
from kivy.app import App
from kivy.clock import mainthread
from kivy.graphics import Color, RoundedRectangle, Rectangle
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.popup import Popup
from kivy.uix.scrollview import ScrollView
from kivy.uix.gridlayout import GridLayout
from kivy.uix.screenmanager import ScreenManager, Screen
from kivy.core.window import Window
from kivy.properties import ListProperty
from kivy.animation import Animation

# ------------------ Dummy Predictions ------------------
def predict_freshness(img_path):
    return "Fresh"

def predict_species(img_path):
    return {"Salmon": 3, "Tuna": 2, "Trout": 1}


# ------------------ Simulated Purple Gradient Background ------------------
class PurpleGradient(FloatLayout):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Simulate a gradient by blending two layers of rectangles
        with self.canvas.before:
            Color(0.2, 0.0, 0.4, 1)  # bottom dark purple
            self.rect_bottom = Rectangle(pos=self.pos, size=self.size)
            Color(0.6, 0.4, 1, 0.6)  # top transparent light purple overlay
            self.rect_top = Rectangle(pos=self.pos, size=self.size)
        self.bind(size=self._update_rect, pos=self._update_rect)

    def _update_rect(self, *args):
        self.rect_bottom.pos = self.pos
        self.rect_bottom.size = self.size
        self.rect_top.pos = self.pos
        self.rect_top.size = self.size


# ------------------ Hover Button ------------------
class FancyButton(Button):
    background_color_normal = ListProperty([0.5, 0.2, 0.8, 1])  # Purple
    background_color_hover = ListProperty([1, 1, 1, 1])         # White

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.background_normal = ''
        self.background_down = ''
        self.background_color = self.background_color_normal
        self.color = (1, 1, 1, 1)
        Window.bind(mouse_pos=self.on_mouse_pos)

    def on_mouse_pos(self, *args):
        if not self.get_root_window():
            return
        inside = self.collide_point(*args[1])
        if inside:
            self.on_hover()
        else:
            self.on_leave()

    def on_hover(self):
        Animation.cancel_all(self)
        # Animate to hover (white background, purple text)
        anim = Animation(background_color=self.background_color_hover, duration=0.25)
        anim.start(self)
        self.color = (0.3, 0.0, 0.5, 1)

    def on_leave(self):
        Animation.cancel_all(self)
        # Animate back to normal (purple background, white text)
        anim = Animation(background_color=self.background_color_normal, duration=0.25)
        anim.start(self)
        self.color = (1, 1, 1, 1)


# ------------------ Home Screen ------------------
class HomeScreen(Screen):
    def __init__(self, manager, **kwargs):
        super().__init__(**kwargs)
        layout = PurpleGradient()

        title = Label(
            text="Fish Recognition System",
            font_size=40,
            bold=True,
            color=(1, 1, 1, 1),
            pos_hint={"center_x": 0.5, "center_y": 0.85}
        )

        identify_btn = FancyButton(
            text="Identify Fish Species",
            size_hint=(0.6, 0.12),
            pos_hint={"center_x": 0.5, "center_y": 0.55},
            font_size=24
        )
        identify_btn.bind(on_press=lambda x: self.open_file_chooser(manager))

        freshness_btn = FancyButton(
            text="Check Freshness",
            size_hint=(0.6, 0.12),
            pos_hint={"center_x": 0.5, "center_y": 0.35},
            font_size=24
        )
        freshness_btn.bind(on_press=lambda x: self.open_file_chooser(manager, freshness=True))

        layout.add_widget(title)
        layout.add_widget(identify_btn)
        layout.add_widget(freshness_btn)
        self.add_widget(layout)

    def open_file_chooser(self, manager, freshness=False):
        from kivy.uix.filechooser import FileChooserListView
        content = FileChooserListView(path=os.getcwd(), filters=["*.jpg", "*.png", "*.jpeg"])
        popup = Popup(title="Select an Image", content=content, size_hint=(0.9, 0.9))

        def file_selected(instance, selection):
            if selection:
                popup.dismiss()
                if freshness:
                    run_prediction_in_thread(manager, selection[0])
                else:
                    run_species_in_thread(manager, selection[0])

        content.bind(on_submit=file_selected)
        popup.open()


# ------------------ Freshness Result Screen ------------------
def show_freshness_result(manager, img_path, result):
    screen = Screen(name="result")
    layout = PurpleGradient()

    img_widget = Image(
        source=img_path,
        size_hint=(0.8, 0.5),
        pos_hint={"center_x": 0.5, "top": 0.9},
        allow_stretch=True,
        keep_ratio=True
    )

    label = Label(
        text=f"Fish Freshness: [b]{result}[/b]",
        markup=True,
        font_size=36,
        bold=True,
        color=(1, 1, 1, 1),
        pos_hint={"center_x": 0.5, "center_y": 0.35}
    )

    back_btn = FancyButton(
        text="Back to Home",
        size_hint=(0.5, 0.1),
        pos_hint={"center_x": 0.5, "center_y": 0.15},
        font_size=24
    )
    back_btn.bind(on_press=lambda x: setattr(manager, "current", "home"))

    layout.add_widget(img_widget)
    layout.add_widget(label)
    layout.add_widget(back_btn)
    screen.add_widget(layout)
    manager.add_widget(screen)
    manager.current = "result"


# ------------------ Species Dashboard ------------------
def show_species_dashboard(manager, img_path, result_dict):
    screen = Screen(name="species_result")
    layout = PurpleGradient()

    img_widget = Image(
        source=img_path,
        size_hint=(0.9, 0.35),
        pos_hint={"center_x": 0.5, "top": 0.95},
        allow_stretch=True,
        keep_ratio=True
    )

    title = Label(
        text="Detected Fish Species",
        font_size=40,
        bold=True,
        color=(1, 1, 1, 1),
        pos_hint={"center_x": 0.5, "center_y": 0.58}
    )

    scroll = ScrollView(size_hint=(0.9, 0.38),
                        pos_hint={"center_x": 0.5, "center_y": 0.27})
    grid = GridLayout(cols=1, spacing=20, padding=10, size_hint_y=None)
    grid.bind(minimum_height=grid.setter('height'))

    for species, count in result_dict.items():
        card = FloatLayout(size_hint_y=None, height=150)
        with card.canvas.before:
            Color(0.05, 0.1, 0.35, 1)  # Dark blue card
            bg_rect = RoundedRectangle(pos=card.pos, size=card.size, radius=[20])

        def update_bg_rect(instance, value):
            bg_rect.pos = instance.pos
            bg_rect.size = instance.size

        card.bind(pos=update_bg_rect, size=update_bg_rect)

        name = Label(
            text=species,
            font_size=32,
            bold=True,
            color=(1, 1, 1, 1),
            size_hint=(1, None),
            height=50,
            pos_hint={"center_x": 0.5, "center_y": 0.65}
        )
        cnt = Label(
            text=f"Count: {count}",
            font_size=28,
            bold=True,
            color=(1, 1, 1, 1),
            size_hint=(1, None),
            height=50,
            pos_hint={"center_x": 0.5, "center_y": 0.35}
        )

        card.add_widget(name)
        card.add_widget(cnt)
        grid.add_widget(card)

    scroll.add_widget(grid)

    back_btn = FancyButton(
        text="Back to Home",
        size_hint=(0.5, 0.1),
        pos_hint={"center_x": 0.5, "center_y": 0.08},
        font_size=24
    )
    back_btn.bind(on_press=lambda x: setattr(manager, "current", "home"))

    layout.add_widget(img_widget)
    layout.add_widget(title)
    layout.add_widget(scroll)
    layout.add_widget(back_btn)
    screen.add_widget(layout)
    manager.add_widget(screen)
    manager.current = "species_result"


# ------------------ Thread Helpers ------------------
def run_prediction_in_thread(manager, img_path):
    popup = Popup(title="Processing...",
                  content=Label(text="Analyzing fish freshness...", font_size=22),
                  size_hint=(0.6, 0.3))
    popup.open()

    def worker():
        result = predict_freshness(img_path)

        @mainthread
        def update_ui():
            popup.dismiss()
            show_freshness_result(manager, img_path, result)

        update_ui()

    threading.Thread(target=worker, daemon=True).start()


def run_species_in_thread(manager, img_path):
    popup = Popup(title="Processing...",
                  content=Label(text="Identifying fish species...", font_size=22),
                  size_hint=(0.6, 0.3))
    popup.open()

    def worker():
        result_dict = predict_species(img_path)

        @mainthread
        def update_ui():
            popup.dismiss()
            show_species_dashboard(manager, img_path, result_dict)

        update_ui()

    threading.Thread(target=worker, daemon=True).start()


# ------------------ Main App ------------------
class MainApp(App):
    def build(self):
        Window.clearcolor = (0, 0, 0, 1)
        manager = ScreenManager()
        manager.add_widget(HomeScreen(manager, name="home"))
        return manager


if __name__ == "__main__":
    MainApp().run()
