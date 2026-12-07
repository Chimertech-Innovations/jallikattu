/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          900: "#0F172A",
          800: "#1E293B",
        },
        emerald: {
          500: "#10B981",
          600: "#059669",
        },
      },
    },
  },
  plugins: [],
};
