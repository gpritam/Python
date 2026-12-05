One time activity on the system
		
		pip install pyqt5
		pip install pyinstaller
		

		
Problem statement:

	Say, following command works within the 'Project root' folder
		
		python .\main.py
		
	Below is the listing of folder content 

Project root
	|--- main.py
	|--- icon.ico
	|--- data
	|	  |--- other.svg

We have to make a package for Windows.
		
Step 1:
	
	Execute the following command within the 'Project root' folder.
		
		pyinstaller --noconsole --icon=icon.ico --add-data="data;data" --add-data="icon.ico;." --name="app_name" main.py
		
	After successful execution of the above commands, you can run the application by double clicking on the executable file named 'app_name' within 'Project root/dist/app_name'
	
Step 2:
	
	
