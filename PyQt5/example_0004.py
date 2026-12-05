# pip install pyqt5

import sys

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton

# Subclass QMainWindow to customize the application's main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
		
        self.setWindowTitle("My App")
        button = QPushButton("Press Me!")
		
        #self.setFixedSize(QSize(400, 300))
        #self.setMinimumSize(QSize(400, 300))
        self.setMaximumSize(QSize(400, 300))
		
        # Set the central widget of the Window.
        self.setCentralWidget(button)

app = QApplication(sys.argv)

window = MainWindow()
window.show()

app.exec()
