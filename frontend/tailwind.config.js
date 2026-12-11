/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#F6F9FC",
        ink: "#14202B",
        muted: "#46586A",
        subtle: "#71828F",
        medical: {
          DEFAULT: "#1568A6",
          dark: "#114F80",
          soft: "#E7F1F9",
        },
        teal: {
          DEFAULT: "#0E8F8A",
        },
        line: "#E4EAF0",
      },
    },
  },
  plugins: [],
};
