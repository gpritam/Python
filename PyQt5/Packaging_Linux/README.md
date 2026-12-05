One time activity on the system
		
		pip3 install pyqt5 pyinstaller
		sudo apt install ruby
		gem install fpm --user-install
		
	If the last command fails, edit .bashrc in your home directory and add the following line:
		
		export PATH="/home/pritam/.gem/ruby/2.5.0/bin:$PATH"
		source ~/.bashrc
		gem install fpm --user-install
		fpm --version
		
	else
		
		fpm --version
		
Problem statement:

	Say, following command works within the 'Project root' directory
		
		python3 main.py
		
	Below is the listing of folder content 

Project root
	|--- main.py
	|--- icon.svg
	|--- data
	|	  |--- other.svg

We have to make a package (${app_name}.deb) for Ubuntu, such that this can be installed on any Ubuntu system with the following command
		
		sudo dpkg -i ${app_name}.deb
		
After installation, if you execute the following command,
		
		ls /opt
		
You will see '${app_name}' within the list of installed softwares.
Also, you can search and run this application on your system.
To uninstall this application, execute the following command
		
		sudo dpkg --purge ${app_name}
		
Step 1:
	
	Execute the following command within the 'Project root' directory.
		
		app_name="carriersim"
		pyinstaller --add-data "data:data" --add-data "icon.svg:." --name "$app_name" main.py
		
	After successful execution of the above commands, you can run the application by double clicking on the executable file named '${app_name}' (in this current case 'CarrierSIM') within 'Project root/dist/${app_name}' (in this case 'Project root/dist/CarrierSIM')
	
Step 2:
	
	Create a file named 'package.sh' in the 'Project root' and put the below listed content. Then execute the following commands in the same terminal
		
		chmod +x package.sh
		./package.sh $app_name
		fpm -C package -s dir -t deb -n "${app_name}" -v 0.1.0 -p ${app_name}.deb
		rm -rf build
		rm -rf dist
		rm -rf package
		rm -f *.spec
		
	After successful execution of the above commands, you will see '${app_name}.deb' (in this case 'CarrierSIM.deb').

Listing of 'package.sh'
		
		#!/bin/sh
		
		# Create a file named '$1.desktop' and write content
		filename=$1.desktop
		touch $filename
		
		echo "[Desktop Entry]" > $filename
		echo " " >> $filename
		echo "# The type of the thing this desktop file refers to (e.g. can be Link)" >> $filename
		echo "Type=Application" >> $filename
		echo " " >> $filename
		echo "# The application name." >> $filename
		echo "Name=CarrierSIM" >> $filename
		echo " " >> $filename
		echo "# Tooltip comment to show in menus." >> $filename
		echo "Comment=Carrier optimizer suite." >> $filename
		echo " " >> $filename
		echo "# The path (folder) in which the executable is run" >> $filename
		echo "Path=/opt/$1" >> $filename
		echo " " >> $filename
		echo "# The executable (can include arguments)" >> $filename
		echo "Exec=/opt/$1/$1" >> $filename
		echo " " >> $filename
		echo "# The icon for the entry, using the name from \`hicolor/scalable\` without the extension." >> $filename
		echo "# You can also use a full path to a file in /opt." >> $filename
		echo "Icon=$1" >> $filename
		
		# Create folders.
		[ -e package ] && rm -r package
		mkdir -p package/opt
		mkdir -p package/usr/share/applications
		mkdir -p package/usr/share/icons/hicolor/scalable/apps
		
		# Copy files (change icon names, add lines for non-scaled icons)
		cp -r dist/$1 package/opt/$1
		cp icon.svg package/usr/share/icons/hicolor/scalable/apps/$1.svg
		mv $1.desktop package/usr/share/applications
		
		# Change permissions
		find package/opt/$1 -type f -exec chmod 644 -- {} +
		find package/opt/$1 -type d -exec chmod 755 -- {} +
		find package/usr/share -type f -exec chmod 644 -- {} +
		chmod +x package/opt/$1/$1
