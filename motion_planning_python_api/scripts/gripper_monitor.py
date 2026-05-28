import tkinter as tk
from tkinter import scrolledtext
import time
from datetime import datetime
import random
import threading

class ValveTighteningMonitor:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("阀门拧紧任务 - 智能监控系统")
        self.root.geometry("500x700")
        self.root.configure(bg="#1a1a1a") # 深色工业风背景

        # 核心物理参数
        self.VCC = 3.3
        self.R_FIXED = 10000 
        self.FORCE_THRESHOLD = 12.0 # 报警阈值：超过 12N 判定为拧不动
        
        self.is_running = True
        self.setup_ui()

    def setup_ui(self):
        # 顶部状态显示
        self.header = tk.Label(self.root, text="SYSTEM READY", font=("Arial", 18, "bold"), 
                              fg="#2ecc71", bg="#1a1a1a", pady=20)
        self.header.pack()

        # 日志区域
        self.log_area = scrolledtext.ScrolledText(self.root, width=55, height=35, 
                                                 font=("Consolas", 10), bg="#000000",
                                                 fg="#ffffff", insertbackground='white')
        self.log_area.pack(padx=20, pady=10)
        
        # 底部警告提示
        self.warning_label = tk.Label(self.root, text="检测状态：正常", font=("微软雅黑", 12),
                                     fg="white", bg="#34495e", height=2)
        self.warning_label.pack(side=tk.BOTTOM, fill=tk.X)

    def calculate_physics(self, state):
        """计算物理量，模拟旋转到拧紧时的压力激增"""
        if state == "OPEN":
            force = random.uniform(0.0, 0.1)
        elif state == "CLAMP":
            force = random.uniform(4.0, 5.0)
        elif state == "ROTATING":
            force = random.uniform(6.0, 8.5) # 正常旋转阻力
        elif state == "STUCK":
            force = random.uniform(14.0, 16.5) # 拧不动时的压力尖峰 (触发报警)
        
        #
        r_fsr = 50000.0 / (force + 0.01)
        v_out = self.VCC * (self.R_FIXED / (r_fsr + self.R_FIXED))
        return force, r_fsr, v_out

    def log(self, action, state, is_alert=False):
        force, res, volt = self.calculate_physics(state)
        timestamp = datetime.now().strftime("[%H:%M:%S.%f]")[:-3]
        
        color = "#e74c3c" if is_alert else "#ffffff" # 报警显示红色
        
        entry = f"{timestamp} >> {action}\n"
        entry += f"  [ 状态 ] {state:<8} | [ 压力 ] {force:.2f} N\n"
        entry += f"  [ 电压 ] {volt:.2f} V   | [ 电阻 ] {int(res)} Ω\n"
        
        if is_alert:
            entry += "  !! ALERT: TORQUE LIMIT REACHED (拧不动信号) !!\n"
            self.header.config(text="TASK STOPPED", fg="#e74c3c")
            self.warning_label.config(text="警告：检测到高强度阻力，已停止任务", bg="#c0392b")
        
        entry += "-"*45 + "\n"
        
        self.log_area.insert(tk.END, entry)
        if is_alert:
            # 将最后一段文字变红
            idx = self.log_area.index(tk.END + "-3l")
            self.log_area.tag_add("warning", idx, tk.END)
            self.log_area.tag_config("warning", foreground="#ff4d4d", font=("Consolas", 10, "bold"))
            
        self.log_area.see(tk.END)

    def run_task(self):
        for i in range(1, 4): # 执行两组任务
            if not self.is_running: break
            
            self.header.config(text=f"TASK SEQUENCE {i}", fg="#3498db")
            self.log(f"--- 任务序列 {i} 启动 ---", "OPEN")
            time.sleep(1.5)

            # 1. 开爪到位
            self.log("机械臂移动：夹爪已张开到位", "OPEN")
            time.sleep(4)

            # 2. 夹紧
            self.log("机械臂动作：成功夹紧阀门", "CLAMP")
            time.sleep(1.5)

            # 3. 旋转 (正常)
            self.log(f"状态监测：阀门旋转中 ({i}/3)...", "ROTATING")
            time.sleep(5)

            # 4. 拧死 (STUCK) - 这是细节所在
            if i == 3: # 假设第二组任务时阀门拧到底了
                self.log("状态监测：阀门旋转中 (3/3)...", "ROTATING")
                time.sleep(1.5)
                self.log("判定：阀门已触底/拧死", "STUCK", is_alert=True)
                self.is_running = False # 停止任务
                break
            else:
                self.log(f"状态监测：阀门旋转完毕 (第{i}组)", "ROTATING")
                time.sleep(4)
                self.log("机械臂动作：松开夹爪并回零", "OPEN")
                time.sleep(2)

        if not self.is_running:
            self.log("系统提示：由于扭矩过载，任务自动安全终止", "OPEN")

    def start_demo(self):
        t = threading.Thread(target=self.run_task)
        t.daemon = True
        t.start()

if __name__ == "__main__":
    app = ValveTighteningMonitor()
    app.root.after(2000, app.start_demo)
    app.root.mainloop()
