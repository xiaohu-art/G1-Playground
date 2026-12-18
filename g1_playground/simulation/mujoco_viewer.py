import glfw
import mujoco


class MujocoViewer:
    """Interactive MuJoCo simulation window."""

    def __init__(
        self,
        model,
        data,
        *,
        width: int = 1280,
        height: int = 720,
    ):
        self.model = model
        self.data = data
        self.window = None
        self.context = None
        self._left_pressed = False
        self._right_pressed = False
        self._middle_pressed = False
        self._last_cursor = (0.0, 0.0)

        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW")
        try:
            self.window = glfw.create_window(width, height, "G1 Playground", None, None)
            if self.window is None:
                raise RuntimeError("Failed to create MuJoCo viewer window")
            glfw.make_context_current(self.window)
            glfw.swap_interval(1)

            self.option = mujoco.MjvOption()
            self.perturb = mujoco.MjvPerturb()
            self.cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(model, self.cam)
            self.scene = mujoco.MjvScene(model, maxgeom=10000)
            self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150.value)

            glfw.set_key_callback(self.window, self._key_callback)
            glfw.set_cursor_pos_callback(self.window, self._cursor_callback)
            glfw.set_mouse_button_callback(self.window, self._mouse_button_callback)
            glfw.set_scroll_callback(self.window, self._scroll_callback)
        except BaseException:
            self.close()
            raise

    def is_running(self) -> bool:
        return self.window is not None and not glfw.window_should_close(self.window)

    def render(self) -> None:
        if not self.is_running():
            return
        glfw.make_context_current(self.window)

        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.context)
        width, height = glfw.get_framebuffer_size(self.window)
        viewport = mujoco.MjrRect(0, 0, width, height)
        mujoco.mjv_updateScene(
            self.model,
            self.data,
            self.option,
            self.perturb,
            self.cam,
            mujoco.mjtCatBit.mjCAT_ALL.value,
            self.scene,
        )
        mujoco.mjr_render(viewport, self.scene, self.context)
        glfw.swap_buffers(self.window)
        glfw.poll_events()

    def close(self) -> None:
        if self.context is not None:
            self.context.free()
            self.context = None
        if self.window is not None:
            glfw.destroy_window(self.window)
            self.window = None
        glfw.terminate()

    def _key_callback(self, window, key, _scancode, action, _mods) -> None:
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            glfw.set_window_should_close(window, True)

    def _mouse_button_callback(self, window, button, action, _mods) -> None:
        pressed = action == glfw.PRESS
        if button == glfw.MOUSE_BUTTON_LEFT:
            self._left_pressed = pressed
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            self._right_pressed = pressed
        elif button == glfw.MOUSE_BUTTON_MIDDLE:
            self._middle_pressed = pressed
        self._last_cursor = glfw.get_cursor_pos(window)

    def _cursor_callback(self, window, xpos, ypos) -> None:
        if not (self._left_pressed or self._right_pressed or self._middle_pressed):
            return
        last_x, last_y = self._last_cursor
        self._last_cursor = (xpos, ypos)
        _, height = glfw.get_framebuffer_size(window)
        shift = (
            glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
            or glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
        )
        if self._right_pressed:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
        elif self._left_pressed:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        else:
            action = mujoco.mjtMouse.mjMOUSE_ZOOM
        mujoco.mjv_moveCamera(
            self.model,
            action,
            (xpos - last_x) / height,
            (ypos - last_y) / height,
            self.scene,
            self.cam,
        )

    def _scroll_callback(self, _window, _x_offset, y_offset) -> None:
        mujoco.mjv_moveCamera(
            self.model,
            mujoco.mjtMouse.mjMOUSE_ZOOM,
            0.0,
            -0.05 * y_offset,
            self.scene,
            self.cam,
        )
