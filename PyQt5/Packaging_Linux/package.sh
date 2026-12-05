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
