
const loginForm = document.getElementById("login-form");
const passwordInput = document.getElementById("password");
const togglePassword = document.getElementById("toggle-password");
const loginError = document.getElementById("login-error");

// Show / hide password
togglePassword.addEventListener("click", () => {
    const isPassword = passwordInput.type === "password";

    passwordInput.type = isPassword ? "text" : "password";
    togglePassword.textContent = isPassword ? "Hide" : "Show";
});

// Login
loginForm.addEventListener("submit", (event) => {
    event.preventDefault();

    const username = document.getElementById("username").value.trim();
    const password = passwordInput.value;

    // Default demonstration admin account
    const adminLogin =
        username === "admin" && password === "DefenceAI@123";

    // Registered local demo accounts
    const users = JSON.parse(
        localStorage.getItem("defence_demo_users") || "[]"
    );

    const registeredUser = users.find(user =>
        user.username.toLowerCase() === username.toLowerCase() &&
        user.password === password
    );

    if (adminLogin || registeredUser) {
        sessionStorage.setItem("defence_demo_authenticated", "true");
        sessionStorage.setItem(
    "defence_demo_fullname",
    adminLogin ? "Administrator" : registeredUser.fullName
);

        window.location.href = "index.html";
    } else {
        loginError.textContent = "Invalid username or password.";
    }
});
