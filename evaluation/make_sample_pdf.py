"""Generate the fictional sample document used by the 20 evaluation questions.

    python -m evaluation.make_sample_pdf

Everything in it is invented. Each entry of PAGES becomes exactly one PDF page.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

OUTPUT = Path(__file__).resolve().parent / "sample_handbook.pdf"

PAGES: list[tuple[str, list[str]]] = [
    ("1. About Meridian Robotics", [
        "This handbook describes Meridian Robotics, a fictional company created only to test a question answering system. Meridian Robotics was founded in 2017 by Anika Rao and Daniel Okafor. Its head office is in Pune and it runs a second assembly site in Coimbatore.",
        "The company designs small mobile robots that move goods inside warehouses and hospitals. It does not build industrial welding arms. At the end of the last financial year the company employed 342 people across engineering, manufacturing, support and administration.",
        "The company works by three principles. Safety comes before delivery dates. Every defect is written down, even a small one. A customer should be able to reach a human being who understands the product.",
        "This handbook applies to all permanent employees. Contract staff follow the safety and information security sections, while their leave and benefits are set by their own contracts. Where this handbook and a signed contract disagree, the signed contract applies.",
    ]),
    ("2. Working Hours and Attendance", [
        "The standard working week is 40 hours, Monday to Friday. Core hours are from 10:30 to 16:00, during which employees are expected to be reachable. Outside core hours each person may choose when to start and finish, after agreeing the pattern with a manager.",
        "Assembly line staff in Coimbatore work in two fixed shifts. The first shift runs from 06:00 to 14:00 and the second from 14:00 to 22:00. A shift allowance of 250 rupees per day is paid for the second shift.",
        "Employees may work from home for up to two days in a week. Assembly, testing laboratory and warehouse roles are not eligible because the work needs physical equipment.",
        "Attendance is recorded through the Kestrel portal. A missed entry can be corrected within five working days by raising a request to the reporting manager. After that period the correction needs approval from the HR operations team.",
    ]),
    ("3. Leave Policy", [
        "Permanent employees receive 18 days of earned leave, 12 days of casual leave and 10 days of sick leave in each calendar year. New joiners receive these in proportion to the months remaining in the year.",
        "Up to 30 days of unused earned leave may be carried into the next year. Casual leave and sick leave lapse on 31 December and cannot be carried forward or exchanged for money.",
        "A sick leave of more than three consecutive days needs a medical certificate. Planned earned leave should be requested at least fourteen days in advance. Leave requests are submitted in the Kestrel portal using form HR-LV-07.",
        "Parental leave is 26 weeks for the primary caregiver and 4 weeks for the secondary caregiver. It may be taken at any time during the first year after a birth or adoption.",
    ]),
    ("4. Expenses and Travel", [
        "Business expenses are claimed with form FIN-EX-22 within 30 days of the date on the bill. Claims submitted later are paid only with written approval from the finance controller.",
        "The daily meal allowance during domestic travel is 900 rupees. For international travel it is 55 US dollars. Receipts are required for any single expense above 500 rupees.",
        "Domestic flights are booked in economy class. Business class is allowed only for flights longer than eight hours and needs approval from a department head. Train journeys longer than six hours may be booked in second class air conditioned coaches.",
        "Approved claims are paid with the next monthly salary. An employee who travels with a company card must upload every receipt within seven days of returning, or the card is paused until the upload is complete.",
    ]),
    ("5. Information Security", [
        "Every account must use multi factor authentication. Passwords need at least 14 characters and are stored in the company password manager. Employees must never share a password, including with the IT team.",
        "Company laptops lock automatically after five minutes of inactivity. Personal USB storage devices may not be connected to any company computer. Files are shared through the internal drive, not through personal email or personal cloud storage.",
        "A lost or stolen device must be reported to the security desk within one hour at extension 4410. The security team can then erase the device remotely.",
        "Suspicious messages are forwarded to the phishing mailbox and then deleted. Anyone who has already clicked a link should report it immediately. Reporting early is never punished.",
        "Access to customer maps and camera recordings is limited to named support engineers. Recordings are deleted after 45 days unless a customer asks in writing for them to be kept for an investigation.",
    ]),
    ("6. Product: Atlas MR-200", [
        "The Atlas MR-200 is a compact mobile robot for hospitals and small warehouses. It carries a payload of up to 200 kilograms and travels at a maximum speed of 1.5 metres per second.",
        "A lithium iron phosphate battery gives about 9 hours of operation. Charging from empty to full takes 2 hours and 30 minutes at the docking station model DK-20.",
        "Navigation uses one front lidar, two depth cameras and wheel encoders. The robot needs a corridor at least 900 millimetres wide. It stops when a person is closer than 400 millimetres in its path.",
        "The operating temperature range is 5 to 40 degrees Celsius. The protection rating is IP42, so it must not be used outdoors in rain or washed with a water jet.",
        "Routine care consists of wiping the camera lenses every week and checking the drive wheels for wound thread or tape every month.",
    ]),
    ("7. Product: Atlas MR-500", [
        "The Atlas MR-500 is the larger model, intended for factory floors. It carries a payload of up to 500 kilograms and travels at a maximum speed of 1.2 metres per second.",
        "Its battery gives about 7 hours of operation and charges in 3 hours and 15 minutes at the docking station model DK-50. The two docking stations are not interchangeable.",
        "The MR-500 has two lidars, one at the front and one at the rear, and four depth cameras. It needs a corridor at least 1400 millimetres wide and keeps a stopping distance of 700 millimetres from people.",
        "The protection rating is IP54. The robot is sold with a lifting top plate that raises a load by 60 millimetres so that it can collect shelves from underneath.",
        "Installation of an MR-500 includes a floor survey. Ramps steeper than 5 percent and gaps wider than 20 millimetres must be corrected before the robot is used.",
    ]),
    ("8. Error Codes", [
        "The robot shows an error code on its screen and writes the same code to the fleet dashboard. The first action in every case is to make sure that nobody is at risk.",
        "E-104 means the lidar view is blocked. Clean the sensor window with a dry microfibre cloth and remove nearby obstacles. The robot resumes by itself.",
        "E-217 means the battery temperature is too high. Move the robot to a cool place and wait at least 20 minutes before charging it.",
        "E-309 means a wheel motor has stalled. Switch off the robot, look for an object caught around the wheel and restart. If the code returns twice in one day, raise a support ticket.",
        "E-412 means the robot has lost its position on the map. Push it to a marked home point and select Relocalise on the screen.",
        "E-550 means the emergency stop circuit is open. Pull the red button out and press the blue reset key. A damaged button must be replaced by a certified technician.",
    ]),
    ("9. Warranty and Support", [
        "Every robot carries a warranty of 24 months from the date of installation. The battery is covered for 12 months or 1500 charge cycles, whichever comes first.",
        "The warranty does not cover damage caused by water, by collision with a vehicle, or by repairs made by people who are not certified by Meridian Robotics. Consumable parts such as wheel treads are also excluded.",
        "Support has three levels. The Bronze plan answers within two business days. The Silver plan answers within eight business hours. The Gold plan answers within two hours at any time of day, including holidays.",
        "To return a part, the customer first obtains a return number beginning with RMA-MR. Parts sent without this number are not accepted by the warehouse.",
        "The support helpline is available to all customers for safety incidents, whatever plan they have bought.",
    ]),
    ("10. Workplace Safety", [
        "Fire drills are held twice a year, in March and September. When the alarm sounds, everyone leaves by the nearest marked exit and gathers at the assembly point in the north car park. Lifts must not be used.",
        "Safety shoes and glasses are compulsory on the assembly floor. Loose jewellery and open hair are not allowed near rotating parts. Visitors must be accompanied at all times.",
        "Damaged or swollen batteries are placed in the yellow sand cabinet next to bay 3 and are never put in ordinary waste. Water must not be used on a lithium fire; the class D extinguisher is kept beside the cabinet.",
        "Any injury or near miss is recorded in form EHS-IR-03 on the same day. The safety officer, Farah Sheikh, reviews every report within two working days and shares the lesson with all teams.",
    ]),
    ("11. Performance and Learning", [
        "Performance is reviewed twice a year, in April and October. Each review compares the goals agreed with the manager against what was delivered, and records one skill to develop in the next period.",
        "Every employee has an annual learning budget of 25000 rupees for courses, books and certification fees. Unused money does not carry over. Five working days of study leave are available for certification exams.",
        "New joiners are on probation for six months. During probation the notice period is 15 days for either side. After confirmation the notice period is 60 days.",
        "Employees may apply for an internal transfer after completing eighteen months in their current role. The present manager is informed once the employee has been shortlisted.",
        "An employee who refers a candidate that is hired receives a referral bonus of 20000 rupees after the new colleague completes ninety days.",
    ]),
    ("12. Complaints and Conduct", [
        "Employees are expected to treat colleagues, customers and suppliers with respect. Gifts from suppliers worth more than 1500 rupees must be declined or handed to the administration team.",
        "A concern may be raised with a manager, with the HR operations team, or through the anonymous Ethics Line on 1800 200 7788. A complaint receives an acknowledgement within three working days.",
        "Investigations are completed within 21 working days wherever possible. Retaliation against a person who raises a concern in good faith is a serious breach and may lead to dismissal.",
        "Employees must declare any outside business that could conflict with their work. The declaration is renewed every January and reviewed by the legal team, which replies in writing with any conditions that apply.",
        "Suppliers are chosen after at least three written quotations for any purchase above 200000 rupees. The reason for the final choice is kept on file.",
    ]),
    ("13. Joining and Onboarding", [
        "A new joiner receives a welcome mail one week before the start date. It lists the documents to bring, the reporting time and the name of the assigned buddy. The buddy is a colleague from a different reporting line who helps with everyday questions during the first month and introduces the new person to neighbouring teams.",
        "On the first morning the IT team hands over a laptop, an access badge and a temporary password that must be changed at first sign in. The manager then walks through the team goals and explains how work is planned, reviewed and released.",
        "During the first two weeks every new joiner completes the safety induction, the information security course and a product walkthrough in the demonstration bay. Access to the assembly floor is given only after the safety induction has been passed. A new joiner who misses a course is booked into the next session automatically.",
        "At the end of the first month the new joiner and the manager hold a short conversation about what is working and what is unclear. Notes from the conversation stay with the two of them and are not part of the formal review. The people team also asks every joiner for suggestions that would have made the first week easier, and updates the welcome mail each quarter.",
    ]),
    ("14. Engineering Process", [
        "Software work is planned in cycles of two weeks. Each cycle begins with a planning meeting and ends with a demonstration of working software to the product owner. Work that is not finished returns to the backlog and is estimated again.",
        "Every change to robot software is reviewed by at least one other engineer before it is merged. Changes that affect braking, obstacle detection or the emergency stop need two reviewers, one of whom must belong to the safety engineering group.",
        "Automated tests run on every change. A release candidate is then driven for 72 hours in the test arena, which contains ramps, glass walls, reflective floors and people walking across the route. Any unexplained stop during this period restarts the clock after the cause has been fixed.",
        "Releases reach customers in stages. A small group of volunteer sites receives the update first. If no serious fault is reported after ten days, the update is offered to everyone else. Customers choose the hour of installation so that robots are not updated while they are carrying goods, and the previous version stays on the robot for rollback.",
    ]),
    ("15. Manufacturing Quality", [
        "Every robot leaves the Coimbatore site with a build record. The record holds the serial numbers of the motors, lidar units, cameras and battery pack, together with the name of the technician who signed each stage.",
        "Incoming parts are sampled before they enter stores. A batch that fails inspection is tagged with a red label, moved to the quarantine rack and returned to the supplier. It is never mixed with accepted stock, even if the production line is waiting.",
        "Final inspection covers brake distance, steering accuracy, charging behaviour and the emergency stop. The inspector may not be the person who assembled the unit. A robot that fails any single check goes back to the line with a written note describing what was seen.",
        "Defects found after delivery are traced to the build record. When the same fault appears in three robots from one batch, the quality lead opens a batch review and decides whether other robots from that batch should be visited before they fail. The result of the review is shared with the purchasing team and the supplier.",
    ]),
    ("16. Customer Installation", [
        "An installation begins with a site visit. The engineer measures corridors and doorways, notes floor materials, checks wireless coverage and speaks with the people who will work next to the robot about their daily routine.",
        "A map is built by driving the robot manually through every area it will use. Restricted zones, one way lanes and waiting points are then drawn on the map. Staircases and loading docks are always marked as restricted, and a physical barrier is recommended where a fall is possible.",
        "Before handover the robot completes a full day of supervised runs under normal traffic. The customer names at least two operators, who are trained to start missions, clear simple faults and stop the robot safely. Training takes half a day and ends with a short practical exercise.",
        "The handover note records the map version, the software version, the agreed restricted zones and any open points. Both sides sign it. The installation engineer remains the first contact for two weeks, after which requests go to the normal support desk.",
    ]),
    ("17. Fleet Dashboard", [
        "The fleet dashboard is a web application that shows where each robot is, what mission it is carrying out and how much charge remains. Operators can pause a mission, send a robot to a waiting point or call it back to its docking station.",
        "Three roles exist in the dashboard. A viewer can only watch. An operator can create and stop missions. An administrator can also edit maps, add users and change the rules for charging. Customers decide which of their staff receive each role and review the list every quarter.",
        "Mission history is kept for one year and can be exported as a spreadsheet. The history shows start time, end time, route length and any codes raised on the way, which helps a site find places where robots wait too long.",
        "When the network drops, a robot finishes its current mission using the map stored on board and then returns to a waiting point. It uploads the missed records when the connection returns. New missions cannot be sent to it while it is offline, and the dashboard shows it in grey.",
    ]),
    ("18. Environment and Community", [
        "Meridian Robotics aims to reduce the waste created by its products and offices. Packaging for spare parts is made of recycled cardboard, and wooden crates used for delivery are collected for reuse whenever the customer agrees.",
        "Old battery packs are never sold as scrap to unregistered dealers. They are collected, discharged and passed to a licensed recycler, and the certificate from the recycler is filed with the build record of the original robot.",
        "The Pune office sorts waste into dry, wet and electronic streams. Printing is set to both sides by default. Teams are asked to switch off test equipment at the end of the day unless an overnight run has been logged on the arena board.",
        "Employees may spend up to two paid days a year on community work, such as teaching basic electronics in a local school or helping at a repair camp. The days are agreed with the manager in advance so that team commitments are still met, and a short note about the activity is shared at the monthly all hands meeting.",
    ]),
]


def build(path: Path = OUTPUT) -> Path:
    styles = getSampleStyleSheet()
    story = []
    for number, (title, paragraphs) in enumerate(PAGES, start=1):
        story.append(Paragraph(escape(title), styles["Heading1"]))
        story.extend(Paragraph(escape(p), styles["BodyText"]) for p in paragraphs)
        if number < len(PAGES):
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=A4, title="Meridian Robotics Handbook (fictional)", invariant=1).build(story)
    return path


if __name__ == "__main__":
    print(f"Created {build()}")
