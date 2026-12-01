const signupForm = document.getElementById("signup-form");
const signupMessage = document.getElementById("signup-message");

signupForm.addEventListener("submit", (event) => {
    event.preventDefault();

    const fullName = document.getElementById("full-name").value.trim();
    const username = document.getElementById("new-username").value.trim();
    const email = document.getElementById("email").value.trim();
    const password = document.getElementById("new-password").value;
    const confirmPassword = document.getElementById("confirm-password").value;

    if (password.length < 8) {
        signupMessage.textContent = "Password must contain at least 8 characters.";
        return;
    }

    if (password !== confirmPassword) {
        signupMessage.textContent = "Passwords do not match.";
        return;
    }

    const users = JSON.parse(localStorage.getItem("defence_demo_users") || "[]");

    const usernameExists = users.some(
        user => user.username.toLowerCase() === username.toLowerCase()
    );

    const emailExists = users.some(
        user => user.email.toLowerCase() === email.toLowerCase()
    );

    if (usernameExists || emailExists) {
        signupMessage.textContent = "Username or email already registered.";
        return;
    }

    users.push({ fullName, username, email, password });

    localStorage.setItem("defence_demo_users", JSON.stringify(users));

    alert("Account created successfully! Please sign in.");
    window.location.href = "login.html";
});