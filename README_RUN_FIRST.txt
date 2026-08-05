Smart Crop Prediction System - BSc CSIT Final Year Project
=========================================================

Project name
------------
Smart Crop Prediction System

What is improved in this version
--------------------------------
1. Homepage redesigned for farmers with agriculture/farming photos, modern cards, and clear project title.
2. Dark mode removed completely from the visible UI.
3. SQLite removed; the system uses XAMPP MySQL/MariaDB.
4. Database name changed to:

   crop_information

5. Password security improved:
   - Strong password validation during signup
   - Secure PBKDF2-SHA256 password hashing
   - HttpOnly session cookies
6. Farmer dashboard added:
   - Total predictions
   - Last predicted crop
   - Average confidence
   - Saved crop plans
   - Recent prediction table
   - Farmer tips
7. Saved crop plan viewing fixed:
   - Save a crop prediction
   - Open Saved Plans page from navbar/dashboard
   - View fertilizer advice, irrigation advice, crop calendar, disease tips, and input values
   - Delete saved plans using a custom confirmation modal
8. Crop information interface improved:
   - Search crops
   - Filter by category
   - View detailed crop information
   - Open individual crop detail page
9. Admin dashboard improved:
   - Modern analytics cards
   - Most predicted crop chart
   - Recent predictions
   - Latest users
   - MySQL/XAMPP database indicator
10. UI polished for final year project demonstration:
   - Farmer-friendly wording
   - Responsive design
   - Better dashboard layout
   - Dynamic toasts and custom modal confirmations

How to set up XAMPP MySQL database
----------------------------------
1. Start XAMPP Control Panel.
2. Start Apache and MySQL.
3. Open phpMyAdmin:

   http://localhost/phpmyadmin

4. Create a new database named:

   crop_information

Or run this SQL command in phpMyAdmin SQL tab:

   CREATE DATABASE crop_information
   CHARACTER SET utf8mb4
   COLLATE utf8mb4_unicode_ci;

You can also run the included setup script:

   python setup_database.py

How to configure database connection
------------------------------------
Open the .env file and keep these default XAMPP values unless your MySQL password is different:

   DB_USER=root
   DB_PASSWORD=
   DB_HOST=localhost
   DB_PORT=3306
   DB_NAME=crop_information

How to run the project
----------------------
1. Open the project folder in VS Code.
2. Open terminal in the project folder.
3. Create virtual environment:

   pip install -r requirements.txt

4. Activate virtual environment:

   venv\Scripts\activate

5. Install requirements:

   pip install -r requirements.txt

6. Start XAMPP MySQL.
7. Create the database:

   python setup_database.py

8. Run Flask:

   python app.py

9. Open browser:

   http://127.0.0.1:5000

Default admin login
-------------------
Username: admin
Password: Admin@12345

Important notes
---------------
- Tables are created automatically when you run python app.py.
- The venv folder is not included because it makes the ZIP large.
- If MySQL does not start, check whether port 3306 is already used by another MySQL service.
- If you previously used a different database name, create/use crop_information for this version.
