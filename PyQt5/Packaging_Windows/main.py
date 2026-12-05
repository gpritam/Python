from PyQt5.QtWidgets import QMainWindow, QApplication, QLabel, QVBoxLayout, QPushButton, QWidget
from PyQt5.QtGui import QIcon
import sys, os, platform

basedir = os.path.dirname(__file__)

if platform.system() == 'Windows':
    try:
        from ctypes import windll  # Only exists on Windows.
        myappid = 'mycompany.myproduct.subproduct.version'
        windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)
    except ImportError:
        pass

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle('CarrierSIM')
        layout = QVBoxLayout()
        label = QLabel('Carrier optimizer suite')
        label.setMargin(10)
        layout.addWidget(label)

        button = QPushButton('Push')
        button.setIcon(QIcon(os.path.join(basedir, 'data', 'other.svg')))
        button.pressed.connect(self.close)
        layout.addWidget(button)

        container = QWidget()
        container.setLayout(layout)

        self.setCentralWidget(container)

        self.show()

if __name__ == '__main__':
    app = QApplication(sys.argv)
	
    if platform.system() == 'Windows':
        app.setWindowIcon(QIcon(os.path.join(basedir, 'icon.ico')))
	
    if platform.system() == 'Linux':
        app.setWindowIcon(QIcon(os.path.join(basedir, 'icon.svg')))
	
    w = MainWindow()
    app.exec_()
